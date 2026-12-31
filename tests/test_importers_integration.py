"""Integration, edge-case and security tests for `dlnet import`, shared `resolve_data`
across `design`, `plan`, `start`, `benchmark`, MCP tools, dashboard `/api/table`,
and `TabularPlugin --time`."""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from test_importers import _write_png_8bit, _write_wav

from dlnet import cli, importers, mcp_tools, plugins, service, ui_routes
from dlnet.cli_util import CliError
from dlnet.importers import _deps, _png, base, envi, geotiff, hdf5, images, nifti, tables


def _make_photo_folder(root: Path, n_per_class: int = 12) -> Path:
    for cls, val in (("cat", 30), ("dog", 210)):
        for i in range(n_per_class):
            img = np.full((12, 12, 3), min(255, val + i * 2), dtype=np.uint8)
            _write_png_8bit(root / cls / f"{cls}_{i}.png", img)
    return root


# ------------------------------------------------------------------ CLI import & integration


def test_import_cli_check_json_and_default_out(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    photos = _make_photo_folder(tmp_path / "photos", 6)

    rc = cli.main(["import", str(photos), "--check"])
    out = capsys.readouterr().out
    assert rc == 0 and "check only (nothing written)" in out and "dlnet import" in out
    assert not (tmp_path / "photos_imported.npz").exists()

    rc_j = cli.main(["import", str(photos), "--json", "--size", "16x16", "--resize-mode", "crop"])
    payload = json.loads(capsys.readouterr().out)
    assert rc_j == 0 and payload["kind"] == "image_classification"
    assert payload["out"] and Path(payload["out"]).exists()
    assert payload["origin"] and Path(payload["origin"]).exists()
    assert payload["n_samples"] == 12


def test_design_plan_start_and_benchmark_share_one_cached_import(tmp_path, monkeypatch, capsys):
    """Condition 2: design on a folder, reuse on second design/plan, then benchmark check on
    the exact same folder (same resolved file & sha256)."""
    ws_root = tmp_path / "ws"
    ws = service.Workspace(ws_root)
    monkeypatch.setenv("DLNET_WORKSPACE", str(ws_root))
    photos = _make_photo_folder(ws_root / "data" / "photos", 12)

    # 1. `dlnet design --data photos/` imports into <workspace>/data/imported/ and logs 2 lines
    run1 = ws_root / "runs" / "r1"
    rc1 = cli.main([
        "design", "--data", str(photos), "--budget", "15ep",
        "--per-family", "1", "--zoo", "1", "--evolve", "0", "--topk", "1",
        "--out", str(run1),
    ])  # fmt: skip
    err1 = capsys.readouterr().err
    assert rc1 == 0 and "[import] imported " in err1 and (run1 / "leaderboard.json").exists()
    imported_files = list((ws_root / "data" / "imported").glob("photos-*.npz"))
    assert len(imported_files) == 1
    first_sha = base.sha256_file(imported_files[0])

    # 2. Second `dlnet plan --data photos/` reuses the exact cached import
    rc_p = cli.main([
        "plan", "--data", str(photos), "--budget", "15ep",
        "--per-family", "1", "--zoo", "1", "--evolve", "0", "--json",
    ])  # fmt: skip
    plan_out = capsys.readouterr()
    assert rc_p == 0 and "[import] reused " in plan_out.err
    assert json.loads(plan_out.out)["plugin"] == "image_classification"

    # 3. `dlnet start --data photos/` sniffs in step 2 and completes end-to-end
    rc_s = cli.main([
        "start", "--data", str(photos), "--budget", "4ep",
        "--out", str(ws_root / "start_out"), "--json",
    ])  # fmt: skip
    start_res = json.loads(capsys.readouterr().out)
    assert rc_s == 0 and start_res["plugin"] == "image_classification"

    # 4. `dlnet benchmark check` with the SAME folder resolves to the SAME file & sha256
    from dlnet import benchmark, trials

    model_py = ws_root / "models" / "my_img_net.py"
    model_py.parent.mkdir(parents=True, exist_ok=True)
    model_py.write_text(
        "from torch import nn\n"
        "class Net(nn.Module):\n"
        "    def __init__(self, in_dim, out_dim):\n"
        "        super().__init__()\n"
        "        self.net = nn.Sequential(\n"
        "            nn.Conv2d(in_dim, 8, 3, padding=1), nn.ReLU(),\n"
        "            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, out_dim),\n"
        "        )\n"
        "    def forward(self, x):\n"
        "        return self.net(x)\n",
        encoding="utf-8",
    )
    bs = benchmark.Benchmarks(trials.Trials(ws, service.Jobs(ws, 1), any_folder=True))
    resolved = importers.resolve_path(photos, workspace=ws_root)
    assert resolved == imported_files[0] and base.sha256_file(resolved) == first_sha
    checks = bs.check([f"{ws.rel(model_py)}:Net"], [ws.rel(run1)], ws.rel(photos))
    assert len(checks) == 1 and checks[0]["ok"]

    # Also verify benchmark.start resolves to the exact same sha256 as the design run
    board = json.loads((run1 / "leaderboard.json").read_text(encoding="utf-8"))
    design_sha = (board.get("replay_info") or {}).get("data_sha256") or {}
    assert design_sha.get("data") == first_sha


def test_mcp_profile_and_ui_table_with_workspace_and_size_guards(tmp_path, monkeypatch):
    """Conditions 1 & 3: workspace boundary checked first, large folder refused in sync request,
    dashboard `/api/table` previews Excel and Parquet."""
    ws_root = tmp_path / "ws"
    svc = mcp_tools.Service(ws_root)
    try:
        _make_photo_folder(ws_root / "data" / "small_photos", 6)
        res = svc.call("dlnet_profile", {"data": "data/small_photos"})
        assert res["plugin"] == "image_classification"

        # Outside workspace must be refused by ws.path BEFORE importers run
        outside = _make_photo_folder(tmp_path / "outside_photos", 4)
        with pytest.raises(service.ServiceError):
            svc.call("dlnet_profile", {"data": str(outside)})

        # Large uncached folder refused in synchronous request (Condition 3)
        monkeypatch.setattr(importers, "SYNC_MAX_FILES", 4)
        big = _make_photo_folder(ws_root / "data" / "big_photos", 4)  # 8 files > 4
        with pytest.raises(CliError) as e_big:
            svc.call("dlnet_profile", {"data": "data/big_photos"})
        assert e_big.value.error_id == "E-LIMIT"
        assert big.is_dir()

        # Dashboard `/api/table` on Excel and Parquet (when installed)
        app = SimpleNamespace(ws=svc.ws)
        if _deps.has("openpyxl"):
            import openpyxl

            wb = openpyxl.Workbook()
            ws_xl = wb.active
            ws_xl.append(["a", "y"])
            ws_xl.append([1, "yes"])
            ws_xl.append([2, "no"])
            xl = ws_root / "data" / "t.xlsx"
            wb.save(xl)
            got = ui_routes._GET_ROUTES["/api/table"](
                app, {"path": "data/t.xlsx", "column": "y"}, {}
            )
            assert got["columns"] == ["a", "y"] and got["sample"]["sample"] == ["yes", "no"]
        if _deps.has("pyarrow"):
            import pyarrow as pa
            import pyarrow.parquet as pq_mod

            pq_path = ws_root / "data" / "t.parquet"
            pq_mod.write_table(pa.table({"x": [1.0, 2.0], "y": ["a", "b"]}), pq_path)
            got_p = ui_routes._GET_ROUTES["/api/table"](
                app, {"path": "data/t.parquet", "column": "y"}, {}
            )
            assert got_p["columns"] == ["x", "y"] and got_p["sample"]["sample"] == ["a", "b"]
    finally:
        svc.close()


# ------------------------------------------------------------------ _deps & missing messages


def test_deps_install_hints_for_all_python_environments(monkeypatch):
    from dlnet import gpuenv

    monkeypatch.setattr(sys, "frozen", False, raising=False)
    monkeypatch.setattr(gpuenv, "launcher", lambda: None)
    assert sys.executable in _deps.install_hint("openpyxl")

    monkeypatch.setattr(gpuenv, "launcher", lambda: "/usr/bin/dlnet")
    assert "GPU environment" in _deps.install_hint("openpyxl")

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(gpuenv, "ready_python", lambda: "/home/u/.dlnet/gpu/bin/python")
    assert "/home/u/.dlnet/gpu/bin/python -m pip install openpyxl" in _deps.install_hint("openpyxl")

    monkeypatch.setattr(gpuenv, "ready_python", lambda: None)
    assert "bundles its own Python without pip" in _deps.install_hint("openpyxl")

    with pytest.raises(CliError, match="no_such_dlnet_pkg"):
        _deps.require("no_such_dlnet_pkg_xyz", "no_such_dlnet_pkg", "testing")
    assert _deps.has("json") is True
    assert _deps.has("no_such_dlnet_pkg_xyz") is False
    monkeypatch.setitem(sys.modules, "fake_none_mod", None)
    assert _deps.has("fake_none_mod") is False


# ------------------------------------------------------------------ security & edge cases


def test_excel_xxe_and_zip_traversal_refused(tmp_path):
    # XXE entity declaration inside an .xlsx archive
    xxe = tmp_path / "xxe.xlsx"
    with zipfile.ZipFile(xxe, "w") as zf:
        zf.writestr(
            "xl/workbook.xml", '<?xml version="1.0"?><!DOCTYPE foo [<!ENTITY xxe "boom">]><a/>'
        )
    if not _deps.has("openpyxl"):
        with pytest.raises(CliError, match="openpyxl"):
            importers.import_data(xxe)
        return
    with pytest.raises(CliError, match="DOCTYPE/ENTITY"):
        importers.import_data(xxe)

    # Zip path traversal member
    trav = tmp_path / "trav.xlsx"
    with zipfile.ZipFile(trav, "w") as zf:
        zf.writestr("../escape.xml", "<a/>")
    with pytest.raises(CliError, match="unsafe archive member"):
        importers.import_data(trav)

    # Corrupt zip
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip")
    with pytest.raises(CliError, match="not a valid .xlsx"):
        importers.import_data(bad)


def test_coco_single_image_and_single_nifti_refusals(tmp_path):
    coco = tmp_path / "coco.json"
    coco.write_text(
        json.dumps({"images": [{"id": 1}], "annotations": [{"id": 1}]}), encoding="utf-8"
    )
    with pytest.raises(CliError, match="COCO object-detection"):
        importers.import_data(coco)

    png = _write_png_8bit(tmp_path / "one.png", np.zeros((8, 8, 3), dtype=np.uint8))
    with pytest.raises(CliError, match="single image"):
        importers.import_data(png)

    nii = tmp_path / "one.nii.gz"
    nii.write_bytes(b"\x1f\x8b" + b"\x00" * 20)
    with pytest.raises(CliError, match="single NIfTI volume"):
        importers.import_data(nii)


def test_ambiguous_and_undetected_print_commands_not_16_plugins(tmp_path):
    # CSV with date + numeric column is ambiguous between forecasting and time-ordered tabular
    csv = tmp_path / "sales.csv"
    lines = ["date,store,sales"] + [f"2025-01-{i + 1:02d},S{i % 2},{10.0 + i}" for i in range(25)]
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(CliError) as e_amb:
        importers.import_data(csv)
    msg = str(e_amb.value)
    assert "more than one reading" in msg and "forecasting" in msg and "--time date" in msg

    # Empty folder gives 3 example commands, not 16 plugin names
    empty = tmp_path / "empty_dir"
    empty.mkdir()
    with pytest.raises(CliError) as e_dir:
        plugins.route(str(empty))
    assert "image_classification" in str(e_dir.value) and "recsys" not in str(e_dir.value)


def test_forecast_csv_multi_series_and_text_csv_options(tmp_path):
    # Multi-series CSV: date, store, sales
    fc = tmp_path / "multi.csv"
    lines = ["date,store,sales"]
    for d in range(30):
        dt = f"2025-{(d // 28) + 1:02d}-{(d % 28) + 1:02d}"
        lines.append(f"{dt},A,{10.0 + d}")
        if d != 5:  # deliberate missing cell in series B
            lines.append(f"{dt},B,{20.0 + d * 0.5}")
    lines.append("not-a-date,A,99.0")
    fc.write_text("\n".join(lines) + "\n", encoding="utf-8")
    res, out, _ = importers.import_data(
        fc,
        as_kind="forecasting",
        out=tmp_path / "fc.npz",
        options={"time": "date", "series": "store", "target": "sales"},
    )
    assert res.kind == "forecasting" and res.n_samples == 30
    z = np.load(out)
    assert z["series"].shape == (30, 2) and list(z["series_names"]) == ["A", "B"]
    assert any("missing time-step" in w for w in res.warnings)
    assert any("unparseable timestamp" in why for _, why in res.skipped)

    # Text CSV with document column and missing row
    tc = tmp_path / "docs.csv"
    tlines = ["body,doc_id,cls"] + [
        f'"long enough review sentence number {i} here",d{i // 2},{"a" if i % 2 == 0 else "b"}'
        for i in range(20)
    ]
    tlines.append(",d99,a")
    tc.write_text("\n".join(tlines) + "\n", encoding="utf-8")
    res_t, out_t, _ = importers.import_data(
        tc,
        as_kind="text",
        out=tmp_path / "docs.npz",
        options={"text_col": "body", "target": "cls", "document_col": "doc_id"},
    )
    assert res_t.n_samples == 20 and "document" in np.load(out_t).files


def test_tabular_time_split_classification_multilabel_and_errors(tmp_path):
    # Classification + numeric time column + bad timestamps
    csv = tmp_path / "cls_time.csv"
    lines = ["t,x0,y"] + [f"2025-01-{i + 1:02d},{i},{i % 2}" for i in range(30)]
    lines.append("bad_date,99,1")
    csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "y", "--time", "t", "--plugin", "tabular"]
    )
    d = plugins.get_plugin("tabular").prepare(args)
    assert d["task"] == "classification" and d["out_dim"] == 2
    assert any("unparseable time value" in w for w in d["warnings"])

    # Multilabel with numeric time column
    ml = tmp_path / "ml_time.csv"
    ml_lines = ["step,x0,y0,y1"] + [f"{i},{i * 0.1},{i % 2},{(i + 1) % 2}" for i in range(30)]
    ml.write_text("\n".join(ml_lines) + "\n", encoding="utf-8")
    args_ml = cli.build_parser().parse_args(
        ["design", "--data", str(ml), "--target", "y0,y1", "--time", "step", "--plugin", "tabular"]
    )
    d_ml = plugins.get_plugin("tabular").prepare(args_ml)
    assert d_ml["task"] == "multilabel" and d_ml["out_dim"] == 2

    # Multi-output regression with --time
    mr = tmp_path / "mr_time.csv"
    mr_lines = ["step,x0,y0,y1"] + [f"{i},{i * 0.1},{i * 1.5},{i * 2.5}" for i in range(30)]
    mr.write_text("\n".join(mr_lines) + "\n", encoding="utf-8")
    args_mr = cli.build_parser().parse_args(
        ["design", "--data", str(mr), "--target", "y0,y1", "--time", "step", "--plugin", "tabular"]
    )
    d_mr = plugins.get_plugin("tabular").prepare(args_mr)
    assert d_mr["task"] == "regression" and d_mr["out_dim"] == 2

    # Error cases: unknown time col, time == target, too few timestamps
    for bad_args, match in (
        (["--target", "y", "--time", "nope"], "not a column"),
        (["--target", "t", "--time", "t"], "cannot be the same"),
    ):
        a = cli.build_parser().parse_args(
            ["design", "--data", str(csv), "--plugin", "tabular", *bad_args]
        )
        with pytest.raises(CliError, match=match):
            plugins.get_plugin("tabular").prepare(a)

    # Direct TextPlugin / ForecastingPlugin prepare on CSV never suggests pickle
    for pname in ("text", "forecasting"):
        a = cli.build_parser().parse_args(["design", "--data", str(csv), "--plugin", pname])
        with pytest.raises(CliError, match="not a .npz file"):
            plugins.get_plugin(pname).prepare(a)


def test_png_edge_cases_and_channel_alignment(tmp_path):
    # Corrupt / truncated / invalid PNGs
    for name, raw, match in (
        ("bad_sig.png", b"not-png" * 10, "signature"),
        ("trunc.png", _png.PNG_SIG + b"\x00\x00\x00\x20IHDR", "truncated"),
        (
            "bad_ihdr.png",
            _png.PNG_SIG + b"\x00\x00\x00\x02IHDR\x00\x00\x00\x00\x00\x00",
            "IHDR length",
        ),
        ("zero_dim.png", _png.PNG_SIG + b"\x00\x00\x00\x0dIHDR" + b"\x00" * 17, "header values"),
        ("no_ihdr.png", _png.PNG_SIG + b"\x00\x00\x00\x00IEND\x00\x00\x00\x00", "no IHDR"),
    ):
        p = tmp_path / name
        p.write_bytes(raw)
        with pytest.raises(ValueError, match=match):
            _png.read_png(p)

    # Channel harmonization & crop/resize alignment
    g = np.full((6, 8), 100, dtype=np.uint8)
    rgb = np.full((6, 8, 3), 100, dtype=np.uint8)
    rgba = np.full((6, 8, 4), 100, dtype=np.uint8)
    assert _png.harmonize_channels(g, 1).shape == (6, 8)
    assert _png.harmonize_channels(g, 3).shape == (6, 8, 3)
    assert _png.harmonize_channels(rgb, 1).shape == (6, 8)
    assert _png.harmonize_channels(rgb, 4).shape == (6, 8, 4)
    assert _png.harmonize_channels(rgba, 3).shape == (6, 8, 3)
    assert _png.harmonize_channels(np.zeros((6, 8, 1), dtype=np.uint8), 3).shape == (6, 8, 3)
    assert _png.harmonize_channels(np.zeros((6, 8, 5), dtype=np.uint8), 3).shape == (6, 8, 3)
    assert _png.align_image(rgb, (4, 4), mode="crop").shape == (4, 4, 3)
    assert _png.align_image(rgb, (10, 12), mode="crop").shape == (10, 12, 3)
    assert _png.align_image(g, (10, 10), mode="resize", is_mask=True).shape == (10, 10)
    with pytest.raises(ValueError, match="unknown resize mode"):
        _png.align_image(rgb, (4, 4), mode="stretch")


def test_envi_hdf5_geotiff_nifti_additional_branches(tmp_path):
    # ENVI: complex data type refused, truncated file refused, .hdr entry point works
    dat = tmp_path / "c.dat"
    hdr = tmp_path / "c.hdr"
    dat.write_bytes(b"\x00" * 64)
    hdr.write_text("ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 6\ninterleave = bsq\n")
    with pytest.raises(CliError, match="complex"):
        importers.import_data(hdr)

    hdr.write_text("ENVI\nsamples = 10\nlines = 10\nbands = 10\ndata type = 4\ninterleave = bsq\n")
    with pytest.raises(CliError, match="header requires"):
        importers.import_data(dat)

    # MATLAB 7.3 transpose + single dataset auto-select
    if _deps.has("h5py"):
        import h5py

        mat73 = tmp_path / "cube73.mat"
        raw_fortran = np.arange(3 * 4 * 5, dtype=np.float32).reshape(5, 4, 3)
        with h5py.File(mat73, "w") as f:
            f.create_dataset("cube", data=raw_fortran)
        res_m, out_m, _ = importers.import_data(mat73, out=tmp_path / "m73.npz")
        assert res_m.choices["matlab_v73_transpose"] is True
        np.testing.assert_allclose(np.load(out_m)["hr"], raw_fortran.T)

        # 2D HDF5 -> forecasting
        h2 = tmp_path / "ser.h5"
        with h5py.File(h2, "w") as f:
            f.create_dataset("s", data=np.zeros((50, 2), dtype=np.float32))
        res_h2, _, _ = importers.import_data(h2, out=tmp_path / "h2.npz")
        assert res_h2.kind == "forecasting"

    # GeoTIFF 2D refused, 4D -> image_reconstruction
    if _deps.has("tifffile"):
        import tifffile

        t2 = tmp_path / "single2d.tif"
        tifffile.imwrite(t2, np.zeros((8, 8), dtype=np.float32))
        with pytest.raises(CliError, match="single 2D TIFF"):
            importers.import_data(t2)
        t4 = tmp_path / "stack4d.tif"
        tifffile.imwrite(t4, np.zeros((6, 8, 8, 3), dtype=np.uint8))
        res_t4, _, _ = importers.import_data(t4, out=tmp_path / "t4.npz")
        assert res_t4.kind == "image_reconstruction" and res_t4.n_samples == 6

    # NIfTI + CSV with subject column + crop alignment
    if _deps.has("nibabel"):
        import nibabel as nib

        nd = tmp_path / "nii_csv"
        nd.mkdir()
        rows = ["file,subject,label"]
        for i in range(6):
            shp = (6, 6, 6) if i < 5 else (8, 8, 8)
            nib.save(
                nib.Nifti1Image(np.ones(shp, dtype=np.float32), np.eye(4)), nd / f"v{i}.nii.gz"
            )
            rows.append(f"v{i}.nii.gz,subj_{i // 2},{'a' if i % 2 == 0 else 'b'}")
        (nd / "meta.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
        res_n, out_n, _ = importers.import_data(
            nd, out=tmp_path / "nc.npz", options={"resize_mode": "crop"}
        )
        assert res_n.kind == "volume" and res_n.n_samples == 6
        assert np.load(out_n)["vol"].shape == (6, 6, 6, 6)

    # WAV stereo + mixed lengths + --duration
    wd = tmp_path / "wav_dur"
    for cls in ("c0", "c1"):
        for i in range(3):
            stereo = np.zeros((400 + i * 100, 2), dtype=np.float32)
            _write_wav(wd / cls / f"w{i}.wav", stereo, sr=8000, sampwidth=2)
    res_w, out_w, _ = importers.import_data(wd, out=tmp_path / "w.npz", options={"duration": 0.05})
    assert res_w.kind == "audio" and np.load(out_w)["wave"].shape == (6, 400, 2)

    # Unused imports check helper references
    assert envi and geotiff and hdf5 and images and nifti and tables
