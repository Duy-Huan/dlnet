"""Tests for every finding of the v2.21.0 data-import review (items 1-13).

One test per behaviour with a descriptive name asserting exact values.
"""

from __future__ import annotations

import argparse
import json
import stat
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from dlnet import cli, core, importers, inference, plugins, tabular_time
from dlnet.cli_util import CliError
from dlnet.importers import _deps, _png, base, envi, geotiff, hdf5, images, tables


def _make_shuffled_sales_csv(path: Path, n_days: int = 120) -> Path:
    rng = np.random.default_rng(0)
    dates = pd.date_range("2023-01-01", periods=n_days)
    rows = [
        (str(d.date()), s, 20.0 + 5.0 * i + 0.05 * k + float(rng.normal()))
        for k, d in enumerate(dates)
        for i, s in enumerate(("hanoi", "hue", "saigon"))
    ]
    pd.DataFrame(rows, columns=["date", "store", "sales"]).sample(frac=1, random_state=1).to_csv(
        path, index=False
    )
    return path


# --- Item 1, 2, 3: exported package preserves --time, uses core.prepare(split=...),
#     keeps same-timestamp rows together, exposes d["units"], and old packages still predict ---


def test_core_prepare_accepts_explicit_split_without_changing_default():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 3)).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.int64)
    d_def = core.prepare(X, y, "classification", seed=0)
    assert d_def["split"]["unit"] == "row"
    tr, va, te = np.arange(0, 18), np.arange(18, 24), np.arange(24, 30)
    d_exp = core.prepare(X, y, "classification", seed=0, split=(tr, va, te))
    np.testing.assert_array_equal(d_exp["split"]["train"], tr)
    np.testing.assert_array_equal(d_exp["split"]["val"], va)
    np.testing.assert_array_equal(d_exp["split"]["test"], te)


def test_tabular_time_split_keeps_same_timestamp_together_and_sets_units(tmp_path):
    csv = _make_shuffled_sales_csv(tmp_path / "sales.csv", n_days=50)
    args = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "sales", "--time", "date", "--plugin", "tabular"]
    )
    d = plugins.get_plugin("tabular").prepare(args)
    # Every split has full core.prepare fields including d["split"] and d["units"]
    assert "split" in d and "units" in d
    assert set(d["units"]) == {"va", "te"}
    assert d["units"]["va"].dtype == np.int64 and len(d["units"]["va"]) == len(d["yva"])
    assert d["units"]["te"].dtype == np.int64 and len(d["units"]["te"]) == len(d["yte"])
    # No timestamp straddles train/val or val/test (all 3 stores of any day stay in one split)
    assert set(d["units"]["va"].tolist()).isdisjoint(set(d["units"]["te"].tolist()))
    tr_idx, va_idx, te_idx = d["split"]["train"], d["split"]["val"], d["split"]["test"]
    assert len(tr_idx) % 3 == 0 and len(va_idx) % 3 == 0 and len(te_idx) % 3 == 0
    assert d["units"]["va"].min() > 0 and d["units"]["te"].min() > d["units"]["va"].max()


def test_design_with_time_exports_working_package_train_tests_and_predict(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    csv = _make_shuffled_sales_csv(tmp_path / "sales.csv", n_days=60)
    out = tmp_path / "run"
    rc = cli.main([
        "design", "--data", str(csv), "--target", "sales", "--time", "date",
        "--budget", "15ep", "--per-family", "1", "--zoo", "1", "--evolve", "0", "--topk", "1",
        "--out", str(out),
    ])  # fmt: skip
    assert rc == 0
    pkg = next(out.glob("top1_*"))
    cfg = json.loads((pkg / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["data"]["time_column"] == "date"
    assert cfg["data"]["target"] == "sales"
    assert (pkg / "tabular_time.py").exists()

    # Package's own train.py runs without --target (uses config.yaml) and matches the search split row by row
    tr_proc = subprocess.run(
        [sys.executable, str(pkg / "train.py"), "--data", str(csv), "--epochs", "2"],
        cwd=pkg,
        capture_output=True,
        text=True,
        check=False,
    )
    assert tr_proc.returncode == 0, tr_proc.stdout + tr_proc.stderr
    assert (pkg / "model.pt").exists() and (pkg / "preprocess.json").exists()

    # Package's own tests pass
    pt_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(pkg / "tests")],
        cwd=pkg,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pt_proc.returncode == 0, pt_proc.stdout + pt_proc.stderr

    # Package's own predict.py runs on the RAW CSV with string dates and produces exact same features
    pred_out = pkg / "pred.npy"
    pr_proc = subprocess.run(
        [sys.executable, str(pkg / "predict.py"), "--data", str(csv), "--out", str(pred_out)],
        cwd=pkg,
        capture_output=True,
        text=True,
        check=False,
    )
    assert pr_proc.returncode == 0, pr_proc.stdout + pr_proc.stderr
    preds = np.load(pred_out)
    assert preds.shape == (180,) and np.isfinite(preds).all()

    # Compare the split & features produced by train.py's helper vs design's plugin.prepare row by row
    args = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "sales", "--time", "date", "--plugin", "tabular"]
    )
    d_search = plugins.get_plugin("tabular").prepare(args)
    meta = json.loads((pkg / "preprocess.json").read_text(encoding="utf-8"))
    X_pred = inference.prepare_input(meta, cfg, str(csv))
    assert X_pred.shape == (180, d_search["in_dim"])
    # Check that date feature values in predict match the sorted search features (not all imputed to median!)
    date_col_idx = meta["preprocess"]["columns"].index("date")
    assert float(X_pred[:, date_col_idx].std()) > 0.5
    # Exact row-by-row split comparison between package's tabular_time and design's prepare
    d_pkg = tabular_time.prepare_time_ordered(
        str(csv),
        "sales",
        "date",
        cfg["task"],
        seed=cfg["split_seed"],
        date_format=cfg["data"]["date_format"],
        core_mod=core,
    )
    for k in ("Xtr", "Xva", "Xte", "ytr", "yva", "yte"):
        assert torch.equal(d_pkg[k], d_search[k]), f"split mismatch in {k}"
    # baselines.ipynb was written cleanly and uses prepare_time_ordered
    nb_path = out / "baselines.ipynb"
    assert nb_path.is_file() and "prepare_time_ordered" in nb_path.read_text(encoding="utf-8")


def test_old_tabular_package_without_time_column_still_loads_and_predicts(tmp_path):
    """Regression guard: packages exported before time_column existed predict identically."""
    csv = tmp_path / "plain.csv"
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"f0": rng.normal(size=40), "f1": rng.normal(size=40), "y": rng.integers(0, 2, 40)}
    )
    df.to_csv(csv, index=False)
    X, y, cols = core.load_csv(str(csv), "y")
    data = core.prepare(X, y, "classification", seed=0)
    data["preprocess"].update(columns=cols, target="y")
    old_meta = {
        "task": "classification",
        "classes": data["classes"],
        "preprocess": data["preprocess"],
    }
    old_cfg = {"plugin": "tabular", "data": {}}  # no time_column key
    X_in = inference.prepare_input(old_meta, old_cfg, str(csv))
    assert X_in.shape == (40, 2) and torch.isfinite(X_in).all()


# --- Item 4: DD/MM/YYYY date detection, disambiguation, >5% refusal, no read-only crash ---


def test_dmy_dates_are_detected_parsed_without_dropping_and_do_not_crash(tmp_path):
    rng = np.random.default_rng(0)
    dates = pd.date_range("2024-01-01", periods=100).delete([5, 6, 50])
    csv = tmp_path / "vn.csv"
    pd.DataFrame(
        {
            "ngay": dates.strftime("%d/%m/%Y"),
            "doanh_thu": np.arange(len(dates)) + rng.normal(size=len(dates)),
        }
    ).sample(frac=1, random_state=0).to_csv(csv, index=False, sep=";")

    # BUG-334 warning fires for DD/MM/YYYY semicolon CSV
    args_no = cli.build_parser().parse_args(
        ["design", "--data", str(csv), "--target", "doanh_thu", "--plugin", "tabular"]
    )
    d_no = plugins.get_plugin("tabular").prepare(args_no)
    assert any("ngay" in w and "--time ngay" in w for w in d_no["warnings"])

    # --time ngay parses ALL 97 rows as day-first, says so, and never hits read-only array error
    args_t = cli.build_parser().parse_args(
        [
            "design",
            "--data",
            str(csv),
            "--target",
            "doanh_thu",
            "--time",
            "ngay",
            "--plugin",
            "tabular",
        ]
    )
    d_t = plugins.get_plugin("tabular").prepare(args_t)
    assert len(d_t["ytr"]) + len(d_t["yva"]) + len(d_t["yte"]) == 97
    assert d_t["preprocess"]["date_format"] == "dmy"
    assert any("day/month/year" in w or "day-first" in w for w in d_t["warnings"])


def test_ambiguous_dates_ask_for_date_format_and_high_bad_rate_refuses(tmp_path):
    # Every row has both day and month <= 12 -> ambiguous!
    amb = tmp_path / "amb.csv"
    rows = ["d,x,y"] + [
        f"0{(i % 9) + 1}/0{((i + 3) % 9) + 1}/2024,{i},{float(i)}" for i in range(40)
    ]
    amb.write_text("\n".join(rows) + "\n", encoding="utf-8")
    args = cli.build_parser().parse_args(
        ["design", "--data", str(amb), "--target", "y", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="--date-format"):
        plugins.get_plugin("tabular").prepare(args)

    # Explicit --date-format dmy resolves the ambiguity
    args_dmy = cli.build_parser().parse_args(
        [
            "design",
            "--data",
            str(amb),
            "--target",
            "y",
            "--time",
            "d",
            "--date-format",
            "dmy",
            "--plugin",
            "tabular",
        ]
    )
    d_ok = plugins.get_plugin("tabular").prepare(args_dmy)
    assert d_ok["preprocess"]["date_format"] == "dmy"

    # >5% unparseable rows are refused instead of silently dropped
    bad = tmp_path / "bad_dates.csv"
    bad_rows = (
        ["d,x,y"]
        + [f"2024-01-{i + 1:02d},{i},{i}" for i in range(20)]
        + [f"junk_{i},{i},{i}" for i in range(10)]
    )
    bad.write_text("\n".join(bad_rows) + "\n", encoding="utf-8")
    args_bad = cli.build_parser().parse_args(
        ["design", "--data", str(bad), "--target", "y", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="could not be parsed"):
        plugins.get_plugin("tabular").prepare(args_bad)


# --- Item 5: forecasting CSV auto-sorts on single date col, asks on multiple, reports gaps & dups ---


def test_forecasting_auto_sorts_single_date_column_and_reports_gaps_and_duplicates(tmp_path):
    dates = pd.date_range("2024-01-01", periods=100).delete([5, 6, 50])
    csv = tmp_path / "vn.csv"
    df = pd.DataFrame(
        {"ngay": dates.strftime("%d/%m/%Y"), "doanh_thu": np.arange(len(dates), dtype=float)}
    )
    # Add one duplicate date and shuffle
    df = pd.concat([df, df.iloc[[10]]], ignore_index=True).sample(frac=1, random_state=0)
    df.to_csv(csv, index=False, sep=";")

    res, out, _ = importers.import_data(csv, as_kind="forecasting", out=tmp_path / "vn.npz")
    s = np.load(out)["series"]
    # Sorted properly -> mean abs step is ~1.0 (not 30+ shuffled nonsense!)
    assert float(np.abs(np.diff(s)).mean()) < 1.5
    assert "ngay" in str(res.choices.get("time_column"))
    joined = " ".join(res.warnings) + " " + json.dumps(res.choices)
    assert "gap" in joined.lower() and "duplicate" in joined.lower() and "1 day" in joined.lower()

    # Multiple date columns without --time -> asks user to pick one
    multi = tmp_path / "two_dates.csv"
    pd.DataFrame(
        {
            "order_date": pd.date_range("2024-01-01", periods=30).strftime("%Y-%m-%d"),
            "ship_date": pd.date_range("2024-01-02", periods=30).strftime("%Y-%m-%d"),
            "sales": np.arange(30, dtype=float),
        }
    ).to_csv(multi, index=False)
    with pytest.raises(CliError, match="--time order_date"):
        importers.import_data(multi, as_kind="forecasting")


# --- Item 6: PRISMA HDF-EOS5 band axis, --band-axis, summary wording, wavelengths ---


def test_prisma_hdf5_band_axis_summary_wording_and_wavelengths(tmp_path):
    he5 = tmp_path / "prisma.he5"
    if not _deps.has("h5py"):
        he5.write_bytes(hdf5.HDF5_MAGIC + b"\x00" * 16)
        with pytest.raises(CliError, match="h5py"):
            importers.import_data(he5)
        return
    import h5py

    rng = np.random.default_rng(0)
    with h5py.File(he5, "w") as f:
        g = f.create_group("HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields")
        g["VNIR_Cube"] = rng.integers(0, 60000, (64, 66, 60), dtype="uint16")
        f.attrs["List_Cw_Vnir"] = np.linspace(400.0, 1000.0, 66, dtype=np.float32)

    res, out, _ = importers.import_data(
        he5,
        out=tmp_path / "p.npz",
        options={"key": "HDFEOS/SWATHS/PRS_L2D_HCO/Data Fields/VNIR_Cube"},
    )
    z = np.load(out)
    assert z["hr"].shape == (64, 60, 66)
    assert "64 x 60 pixels, 66 bands" in res.shape_summary
    assert "wavelengths" in z.files and z["wavelengths"].shape == (66,)

    # Explicit --band-axis overrides on a generic HDF5 cube, and auto warns when last axis looks spatial
    gen = tmp_path / "gen.h5"
    with h5py.File(gen, "w") as f:
        f.create_dataset("cube", data=np.zeros((8, 32, 32), dtype=np.float32))
    res_auto, _, _ = importers.import_data(gen, out=tmp_path / "ga.npz")
    assert any("--band-axis" in w for w in res_auto.warnings)
    res_ax0, out_ax0, _ = importers.import_data(
        gen, out=tmp_path / "g0.npz", options={"band_axis": 0}
    )
    assert np.load(out_ax0)["hr"].shape == (32, 32, 8)
    assert "32 x 32 pixels, 8 bands" in res_ax0.shape_summary


# --- Item 7: EXIF orientation on JPEG photos ---


def test_jpeg_exif_orientation_is_applied_and_recorded(tmp_path):
    root = tmp_path / "exif"
    if not _deps.has("PIL"):
        for cls in ("a", "b"):
            (root / cls).mkdir(parents=True)
            (root / cls / "0.jpg").write_bytes(b"\xff\xd8\xff\xd9")
        with pytest.raises(CliError, match="Pillow"):
            importers.import_data(root)
        return
    from PIL import Image

    rng = np.random.default_rng(0)
    ex = Image.Exif()
    ex[274] = 6  # 90 deg CW: raw (20, 40, 3) becomes (40, 20, 3) after EXIF transpose
    for cls in ("a", "b"):
        (root / cls).mkdir(parents=True)
        for i in range(4):
            Image.fromarray((rng.random((20, 40, 3)) * 255).astype("uint8")).save(
                root / cls / f"{i}.jpg", exif=ex
            )
    res, out, _ = importers.import_data(root, out=tmp_path / "exif.npz")
    z = np.load(out)
    assert z["X"].shape == (8, 40, 20, 3)
    assert "exif_orientation" in res.choices


# --- Item 8: pre-split train/val/test class folders + --only ---


def test_presplit_train_val_test_folders_and_only_filter(tmp_path):
    from test_importers import _write_png_8bit

    root = tmp_path / "split"
    rng = np.random.default_rng(0)
    for sp, n in (("train", 6), ("val", 3), ("test", 3)):
        for cls in ("cat", "dog"):
            (root / sp / cls).mkdir(parents=True)
            for i in range(n):
                _write_png_8bit(
                    root / sp / cls / f"{i}.png",
                    (rng.random((16, 16, 3)) * 255).astype("uint8"),
                )

    res_all, _out_all, _ = importers.import_data(root, out=tmp_path / "all.npz")
    assert res_all.kind == "image_classification" and res_all.n_samples == 24
    assert any("--only train" in w for w in res_all.warnings)

    res_tr, out_tr, _ = importers.import_data(
        root, out=tmp_path / "tr.npz", options={"only": "train"}
    )
    assert res_tr.n_samples == 12
    assert np.load(out_tr)["X"].shape == (12, 16, 16, 3)


# --- Item 9: mask suffix matching (_mask, _label, _gt, _seg) + 0/255 -> 0/1 ---


def test_mask_suffixes_and_binary_0_255_normalization(tmp_path):
    from test_importers import _write_png_8bit

    root = tmp_path / "seg"
    (root / "images").mkdir(parents=True)
    (root / "masks").mkdir(parents=True)
    rng = np.random.default_rng(0)
    suffixes = ("_mask", "_label", "_gt", "_seg")
    for i in range(8):
        suf = suffixes[i % len(suffixes)]
        _write_png_8bit(
            root / "images" / f"s{i}.png",
            (rng.random((16, 16, 3)) * 255).astype("uint8"),
        )
        m = np.zeros((16, 16), dtype=np.uint8)
        m[2:10, 2:10] = 255
        _write_png_8bit(root / "masks" / f"s{i}{suf}.png", m)

    res, out, _ = importers.import_data(root, out=tmp_path / "seg.npz")
    z = np.load(out)
    assert res.kind == "image_segmentation" and res.n_samples == 8
    assert sorted(np.unique(z["y"]).tolist()) == [0, 1]
    assert "0/255" in str(res.choices.get("mask_values", ""))


# --- Item 10: per-user cache dir (mode 0700, not /tmp, symlink refused) ---


def test_per_user_cache_dir_uses_home_mode_0700_and_refuses_symlinks(tmp_path, monkeypatch):
    monkeypatch.delenv("DLNET_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    fake_cache = tmp_path / "user_cache"
    monkeypatch.setenv("DLNET_CACHE_DIR", str(fake_cache))
    cdir = importers._cache_dir(None)
    assert cdir == fake_cache / "imported"
    assert "/tmp/dlnet-imported" not in str(cdir)
    assert cdir.is_dir() and stat.S_IMODE(cdir.stat().st_mode) == 0o700

    # Refuses symlink cache dir
    sym_cache = tmp_path / "sym_cache"
    sym_cache.symlink_to(tmp_path / "elsewhere")
    monkeypatch.setenv("DLNET_CACHE_DIR", str(sym_cache))
    with pytest.raises(CliError, match="symlink"):
        importers._cache_dir(None)


# --- Item 12 & 13: text auto-read notice (--plugin tabular) + "data for train.py:" ---


def test_text_csv_auto_notice_and_data_for_train_py_in_design_output_and_report(
    tmp_path, monkeypatch, capsys
):
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setenv("DLNET_WORKSPACE", str(ws))
    rev = tmp_path / "rev.csv"
    rng = np.random.default_rng(0)
    words = [
        "nice",
        "quiet",
        "house",
        "near",
        "the",
        "river",
        "with",
        "garden",
        "and",
        "two",
        "floors",
        "big",
        "old",
        "new",
        "small",
    ]
    pd.DataFrame(
        {
            "review": [" ".join(rng.choice(words, 9)) for _ in range(40)],
            "stars": rng.integers(1, 4, 40),
        }
    ).to_csv(rev, index=False)

    out = tmp_path / "run_rev"
    rc = cli.main([
        "design", "--data", str(rev), "--target", "stars",
        "--budget", "10ep", "--per-family", "1", "--zoo", "1", "--evolve", "0", "--topk", "1",
        "--out", str(out),
    ])  # fmt: skip
    err = capsys.readouterr().err
    assert rc == 0
    # Item 12: clear one-line notice naming --plugin tabular
    assert "--plugin tabular" in err
    # Item 13: "data for train.py:" printed in design output AND written into report.md
    assert "data for train.py:" in err
    pkg = next(out.glob("top1_*"))
    report_md = (pkg / "report.md").read_text(encoding="utf-8")
    assert "data for train.py:" in report_md
    assert "imported" in report_md and ".npz" in report_md

    # Silence unused imports check
    assert _png and base and envi and geotiff and hdf5 and images and tables


# --- Additional named behaviour tests for full edge-case & branch coverage ---


def test_tabular_time_date_parsing_formats_and_ambiguous_detection(tmp_path):
    # MDY inferred from values > 12 in second field
    s_mdy = pd.Series(["01/25/2024", "02/14/2024", "03/30/2024"])
    ts_mdy, fmt_mdy, note_mdy = tabular_time.parse_dates(s_mdy, "d")
    assert fmt_mdy == "mdy" and "month-first" in str(note_mdy)
    assert int(ts_mdy.iloc[0].month) == 1 and int(ts_mdy.iloc[0].day) == 25

    # Equal day/month numbers resolve cleanly as dmy; invalid >12 in both falls back to mixed
    ts_eq, fmt_eq, _ = tabular_time.parse_dates(
        pd.Series(["05/05/2024", "06/06/2024", "07/07/2024"]), "d"
    )
    assert fmt_eq == "dmy" and ts_eq.notna().all()
    assert tabular_time._infer_slash_order(["25/25/2024", "26/26/2024"], "d") == (None, None)

    # datetime64 passthrough, YMD slash fallback, mixed named months, explicit strftime
    dt_s = pd.Series(pd.date_range("2024-01-01", periods=3))
    assert tabular_time.parse_dates(dt_s, "d")[1] == "datetime"
    ts_ymd, fmt_ymd, _ = tabular_time.parse_dates(
        pd.Series(["2024/01/05", "2024/01/06", "2024/01/07"]), "d"
    )
    assert fmt_ymd == "ymd" and ts_ymd.notna().all()
    ts_mix, fmt_mix, _ = tabular_time.parse_dates(
        pd.Series(["Jan 12, 2024", "Feb 14, 2024", "Mar 15, 2024"]), "d"
    )
    assert fmt_mix == "mixed" and ts_mix.notna().all()
    ts_fmt, fmt_pat, _ = tabular_time.parse_dates(
        pd.Series(["25.12.2024", "26.12.2024", "27.12.2024"]), "d", date_format="%d.%m.%Y"
    )
    assert fmt_pat == "%d.%m.%Y" and ts_fmt.notna().all()

    # Ambiguous slash dates (all <= 12) are STILL detected by detect_date_columns
    df_amb = pd.DataFrame(
        {"d": ["01/02/2024", "02/03/2024", "03/04/2024", "04/05/2024"], "y": [1, 2, 3, 4]}
    )
    assert tabular_time.detect_date_columns(df_amb) == ["d"]


def test_tabular_time_split_edge_cases_numeric_cleaning_and_load_features(tmp_path):
    # Too few distinct timestamps raises ValueError
    with pytest.raises(ValueError, match="at least 3 distinct"):
        tabular_time.time_split_indices(np.array([1, 1, 2, 2]))

    # Skewed timestamps where 80% target falls past the last change point -> falls back to valid[-1]
    tr, va, te, units = tabular_time.time_split_indices(np.array([1, 2, 3, 3, 3, 3, 3, 3, 3, 3]))
    assert len(tr) >= 1 and len(va) >= 1 and len(te) >= 1
    assert set(units["va"].tolist()).isdisjoint(set(units["te"].tolist()))

    # Numeric-text column with <10% non-numeric entries, inf value, string task, default core_mod
    csv = tmp_path / "dirty.csv"
    rows = ["t,num_txt,cat,y"]
    for i in range(40):
        nt = "bad" if i == 0 else ("inf" if i == 1 else str(float(i)))
        rows.append(f"{i},{nt},{'A' if i % 2 == 0 else 'B'},{float(i)}")
    csv.write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Test with warnings=None directly on load_csv_time, plus prepare_time_ordered with string task
    X_direct, *_ = tabular_time.load_csv_time(str(csv), "y", "t")
    assert X_direct.shape[0] == 40
    d = tabular_time.prepare_time_ordered(str(csv), "y", "t", "regression", seed=0)
    assert d["task"] == "regression" and d["in_dim"] == len(d["preprocess"]["columns"])
    assert any("non-numeric" in w for w in d["warnings"])

    # Standalone import path (_resolve_core when __package__ is empty)
    orig_pkg = tabular_time.__package__
    try:
        sys.path.insert(0, str(Path(core.__file__).parent))
        tabular_time.__package__ = ""
        assert tabular_time._resolve_core(None).__name__ == "core"
    finally:
        tabular_time.__package__ = orig_pkg
        sys.path.pop(0)

    # load_features_time with numeric column, missing time column, and completely mismatched CSV
    raw_pred = tmp_path / "pred_num.csv"
    raw_pred.write_text("t,num_txt,cat\n10,5.0,A\n20,inf,B\n", encoding="utf-8")
    Xp = tabular_time.load_features_time(str(raw_pred), d["preprocess"])
    assert Xp.shape == (2, d["in_dim"]) and np.isnan(
        Xp[1, d["preprocess"]["columns"].index("num_txt")]
    )

    no_time_csv = tmp_path / "no_t.csv"
    no_time_csv.write_text("num_txt,cat\n5.0,A\n", encoding="utf-8")
    Xp_nt = tabular_time.load_features_time(str(no_time_csv), d["preprocess"])
    assert np.isnan(Xp_nt[0, d["preprocess"]["columns"].index("t")])

    wrong_csv = tmp_path / "wrong.csv"
    wrong_csv.write_text("unrelated\n1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="none of the columns"):
        tabular_time.load_features_time(str(wrong_csv), d["preprocess"])


def test_tabular_plugin_error_mapping_and_duplicate_date_format_arg(tmp_path):
    ap = argparse.ArgumentParser()
    ap.add_argument("--time")
    ap.add_argument("--date-format")
    plugins.get_plugin("tabular").add_arguments(ap)

    csv = tmp_path / "amb.csv"
    csv.write_text("d,x,y\n01/02/2024,1,0\n02/03/2024,2,1\n03/04/2024,3,0\n04/05/2024,4,1\n")
    p = cli.build_parser()
    # Unknown --time column -> E-OPTION-VALUE
    a_unk = p.parse_args(
        ["design", "--data", str(csv), "--target", "y", "--time", "nope", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="not a column"):
        plugins.get_plugin("tabular").prepare(a_unk)
    # --time == --target -> E-OPTION-VALUE
    a_same = p.parse_args(
        ["design", "--data", str(csv), "--target", "d", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="cannot be the same"):
        plugins.get_plugin("tabular").prepare(a_same)
    # Ambiguous --date-format -> E-OPTION-VALUE
    a_amb = p.parse_args(
        ["design", "--data", str(csv), "--target", "y", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="--date-format"):
        plugins.get_plugin("tabular").prepare(a_amb)

    # Missing --target raises E-TARGET-REQUIRED; plain numeric CSV prepares without date warning
    a_not = p.parse_args(["design", "--data", str(csv), "--plugin", "tabular"])
    with pytest.raises(CliError, match="--target"):
        plugins.get_plugin("tabular").prepare(a_not)
    plain = tmp_path / "plain.csv"
    pd.DataFrame({"x1": np.arange(40, dtype=float), "y": np.arange(40) % 2}).to_csv(
        plain, index=False
    )
    a_plain = p.parse_args(["design", "--data", str(plain), "--target", "y", "--plugin", "tabular"])
    d_plain = plugins.get_plugin("tabular").prepare(a_plain)
    assert d_plain["task"] == "classification" and not any(
        "future rows" in w for w in d_plain["warnings"]
    )


def test_forecasting_step_units_irregular_steps_and_date_errors(tmp_path):
    assert tables._format_step(5.0, False) == "5"
    assert tables._format_step(3600.0, True) == "1 hour"
    assert tables._format_step(7200.0, True) == "2 hours"
    assert tables._format_step(60.0, True) == "1 min"
    assert tables._format_step(300.0, True) == "5 min"
    assert tables._format_step(15.0, True) == "15s"

    # Multi-series with duplicate (time, series) pairs + explicit --date-format dmy
    ms = tmp_path / "ms_dup.csv"
    rows = ["d,store,v"]
    for i in range(15):
        day = f"{i + 1:02d}/01/2024"
        rows.append(f"{day},A,{i}")
        rows.append(f"{day},B,{i + 10}")
    rows.append("01/01/2024,A,99")  # duplicate (time, series)
    ms.write_text("\n".join(rows) + "\n")
    res_ms = tables.read(
        ms, {"as_kind": "forecasting", "time": "d", "series": "store", "date_format": "dmy"}
    )
    assert any("duplicate" in w for w in res_ms.warnings)
    assert res_ms.choices.get("date_format") == "dmy"

    # Shorter irregular step (e.g. hourly data with one 5-minute step)
    irr = tmp_path / "irr.csv"
    ts_list = list(pd.date_range("2024-01-01 00:00", periods=15, freq="1h"))
    ts_list.append(pd.Timestamp("2024-01-01 00:05"))
    pd.DataFrame(
        {"t": [str(x) for x in ts_list], "v": np.arange(len(ts_list), dtype=float)}
    ).to_csv(irr, index=False)
    res_irr = tables.read(irr, {"as_kind": "forecasting", "time": "t"})
    assert any("irregular step" in w for w in res_irr.warnings)

    # Constant timestamp (<2 unique timestamps) hits early return in _check_time_regularity
    const_csv = tmp_path / "const.csv"
    pd.DataFrame({"t": ["2024-01-01"] * 12, "v": np.arange(12, dtype=float)}).to_csv(
        const_csv, index=False
    )
    res_const = tables.read(const_csv, {"as_kind": "forecasting", "time": "t"})
    assert "usual_step" not in res_const.choices

    # Small fraction (<=5%) of unparseable timestamps is dropped and recorded in skipped
    small_bad = tmp_path / "small_bad.csv"
    ds_list = [f"2024-01-{i + 1:02d}" for i in range(25)] + ["not-a-date"]
    pd.DataFrame({"t": ds_list, "v": np.arange(26, dtype=float)}).to_csv(small_bad, index=False)
    res_sb = tables.read(small_bad, {"as_kind": "forecasting", "time": "t"})
    assert res_sb.n_samples == 25 and any(
        "unparseable timestamp" in why for _, why in res_sb.skipped
    )

    # Numeric --time column sorts ascending and reports numeric usual step
    num_t = tmp_path / "num_t.csv"
    pd.DataFrame({"step": np.arange(15, 0, -1), "v": np.arange(15, dtype=float)}).to_csv(
        num_t, index=False
    )
    res_nt = tables.read(num_t, {"as_kind": "forecasting", "time": "step"})
    assert res_nt.choices["usual_step"] == "1" and "date_format" not in res_nt.choices

    # Forecasting ambiguous dates raise CliError
    amb = tmp_path / "amb_fc.csv"
    pd.DataFrame(
        {"d": [f"{(i % 10) + 1:02d}/02/2024" for i in range(12)], "v": np.arange(12)}
    ).to_csv(amb, index=False)
    with pytest.raises(CliError, match="--date-format"):
        tables.read(amb, {"as_kind": "forecasting", "time": "d"})


def test_envi_micrometer_wavelengths_geotiff_and_hdf5_band_axes(tmp_path):
    # ENVI micrometer wavelengths converted to nm
    dat = tmp_path / "um.dat"
    hdr = tmp_path / "um.hdr"
    np.zeros((3, 4, 4), dtype=np.float32).tofile(dat)
    hdr.write_text(
        "ENVI\nsamples = 4\nlines = 4\nbands = 3\ndata type = 4\ninterleave = bsq\n"
        "wavelength units = Micrometers\nwavelength = {0.45, 0.55, 0.65}\n"
    )
    r_envi = envi.read(dat, {})
    assert np.allclose(r_envi.arrays["wavelengths"], [450.0, 550.0, 650.0])
    assert "4 x 4 pixels, 3 bands" in r_envi.shape_summary

    # GeoTIFF --band-axis 0, 1, 2, invalid, and ambiguous auto warning
    if _deps.has("tifffile"):
        import tifffile

        tf = tmp_path / "ax.tif"
        tifffile.imwrite(tf, np.zeros((10, 8, 6), dtype=np.float32))
        assert geotiff.read(tf, {"band_axis": 0}).arrays["hr"].shape == (8, 6, 10)
        assert geotiff.read(tf, {"band_axis": 1}).arrays["hr"].shape == (10, 6, 8)
        assert geotiff.read(tf, {"band_axis": 2}).arrays["hr"].shape == (10, 8, 6)
        assert any("--band-axis" in w for w in geotiff.read(tf, {}).warnings)
        with pytest.raises(CliError, match="bad --band-axis"):
            geotiff.read(tf, {"band_axis": "bad"})
        with pytest.raises(CliError, match="bad --band-axis"):
            geotiff.read(tf, {"band_axis": 9})

    # HDF5 SWIR padded wavelengths, wrong-length root attr ignored, dataset attrs wavelengths, 1D dataset um->nm, --band-axis 1/2/bad
    if _deps.has("h5py"):
        import h5py

        h1 = tmp_path / "swir.he5"
        with h5py.File(h1, "w") as f:
            g = f.create_group("HDFEOS/SWATHS/PRS_L1_HCO/Data Fields")
            g["SWIR_Cube"] = np.zeros((10, 5, 8), dtype=np.float32)
            f.attrs["List_Cw_Vnir"] = np.array([400.0, 500.0])  # wrong length -> skipped
            f.attrs["List_Cw_Swir"] = np.array([0.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0, 0.0])
        r_sw = hdf5.read(h1, {"key": "HDFEOS/SWATHS/PRS_L1_HCO/Data Fields/SWIR_Cube"})
        assert r_sw.arrays["hr"].shape == (10, 8, 5)
        assert np.allclose(r_sw.arrays["wavelengths"], [1100, 1200, 1300, 1400, 1500])

        h_badattr = tmp_path / "bad_attr.h5"
        with h5py.File(h_badattr, "w") as f:
            f.create_dataset("cube", data=np.zeros((6, 6, 4), dtype=np.float32))
            f.attrs["wavelengths"] = np.array([400.0, 500.0])  # wrong length even after >0 filter
        assert "wavelengths" not in hdf5.read(h_badattr, {"key": "cube"}).arrays

        h2 = tmp_path / "ds_attr.h5"
        with h5py.File(h2, "w") as f:
            ds = f.create_dataset("cube", data=np.zeros((8, 6, 4), dtype=np.float32))
            ds.attrs["wavelengths"] = np.array([0.4, 0.5, 0.6, 0.7])
        r_h2 = hdf5.read(h2, {"key": "cube", "band_axis": 2})
        assert np.allclose(r_h2.arrays["wavelengths"], [400.0, 500.0, 600.0, 700.0])
        assert hdf5.read(h2, {"key": "cube", "band_axis": 1}).arrays["hr"].shape == (8, 4, 6)
        with pytest.raises(CliError, match="bad --band-axis"):
            hdf5.read(h2, {"key": "cube", "band_axis": "bad"})
        with pytest.raises(CliError, match="bad --band-axis"):
            hdf5.read(h2, {"key": "cube", "band_axis": 7})

        h3 = tmp_path / "wl_ds.h5"
        with h5py.File(h3, "w") as f:
            f.create_dataset("cube", data=np.zeros((6, 6, 3), dtype=np.float32))
            f.create_dataset("wavelengths", data=np.array([500.0, 600.0, 700.0], dtype=np.float32))
        r_h3 = hdf5.read(h3, {"key": "cube"})
        assert np.allclose(r_h3.arrays["wavelengths"], [500.0, 600.0, 700.0])


def test_presplit_folder_edge_cases_exif_direct_and_home_cache(tmp_path, monkeypatch):
    from test_importers import _write_png_8bit

    # _find_split_class_dirs on file + empty subdirs + test-only split + symlink + bad --only + train,val pooling
    f = tmp_path / "f.txt"
    f.write_text("x")
    assert images._find_split_class_dirs(f) == []
    with pytest.raises(CliError, match="pre-split"):
        images.read(tmp_path, {}, importer_name="image_split_folders")

    root = tmp_path / "sp_edge"
    (root / "train" / "empty_cls").mkdir(parents=True)
    (root / "val" / "empty_cls").mkdir(parents=True)
    assert images._find_split_class_dirs(root) == []

    for sp in ("train", "val"):
        for cls in ("a", "b"):
            _write_png_8bit(root / sp / cls / "0.png", np.zeros((8, 8, 3), dtype=np.uint8))
    (root / "train" / "sym_cls").symlink_to(root / "train" / "a")
    (root / "test").symlink_to(root / "val")
    res_tv = images.read(root, {"only": "train,val"}, importer_name="image_split_folders")
    assert res_tv.n_samples == 4 and any("pooled pre-split" in w for w in res_tv.warnings)
    assert any("sym_cls" in p for p, _ in res_tv.skipped)
    res_all = images.read(root, {}, importer_name="image_split_folders")
    assert any("test" in p and "symlink" in why for p, why in res_all.skipped)
    with pytest.raises(CliError, match="unknown split"):
        images.read(root, {"only": "bogus"}, importer_name="image_split_folders")

    # Test-only split (no non-test splits) + single-class selected split error
    test_only = tmp_path / "test_only"
    for cls in ("a", "b"):
        _write_png_8bit(test_only / "test" / cls / "0.png", np.zeros((8, 8, 3), dtype=np.uint8))
    assert any(g.importer == "image_split_folders" for g in images.sniff(test_only))
    one_cls_sp = tmp_path / "one_cls_sp"
    _write_png_8bit(one_cls_sp / "train" / "a" / "0.png", np.zeros((8, 8, 3), dtype=np.uint8))
    _write_png_8bit(one_cls_sp / "val" / "b" / "0.png", np.zeros((8, 8, 3), dtype=np.uint8))
    with pytest.raises(CliError, match="at least 2 class"):
        images.read(one_cls_sp, {"only": "train"}, importer_name="image_split_folders")

    # Direct read_image with EXIF orientation and exif_stats=None
    if _deps.has("PIL"):
        from PIL import Image

        ex = Image.Exif()
        ex[274] = 6
        jpg = tmp_path / "rot.jpg"
        Image.fromarray(np.zeros((10, 20, 3), dtype=np.uint8)).save(jpg, exif=ex)
        assert _png.read_image(jpg).shape == (20, 10, 3)

    # _user_cache_dir without DLNET_CACHE_DIR uses Path.home()/.dlnet/cache/imported (mocked home!)
    monkeypatch.delenv("DLNET_WORKSPACE", raising=False)
    monkeypatch.delenv("DLNET_CACHE_DIR", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "fake_home")
    monkeypatch.chdir(tmp_path)
    c1 = importers._cache_dir(None)
    c2 = importers._cache_dir(None)  # second call hits existing dirs branch
    assert c1 == c2 == tmp_path / "fake_home" / ".dlnet" / "cache" / "imported"
    assert stat.S_IMODE(c1.stat().st_mode) == 0o700


def test_pack_replay_and_cached_auto_text_csv_notice(tmp_path, monkeypatch):
    # Pack replay preserves --time and --date-format
    from dlnet import cli_schema, design_run

    args = cli.build_parser().parse_args(
        [
            "design",
            "--data",
            "sales.csv",
            "--target",
            "sales",
            "--time",
            "date",
            "--date-format",
            "dmy",
        ]
    )
    rep = design_run.replay_of(args)
    assert rep["time"] == "date" and rep["date_format"] == "dmy"
    argv = cli_schema.argv("design", rep)
    assert "--time=date" in argv and "--date-format=dmy" in argv

    # Cached reuse of auto-text CSV still emits the --plugin tabular notice
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws_txt"))
    rev = tmp_path / "rev2.csv"
    rev.write_text(
        "review,stars\n"
        + "\n".join(
            f'"this is a long product review sentence number {i}",{(i % 3) + 1}' for i in range(12)
        )
        + "\n"
    )
    logs: list[str] = []
    r1 = importers.resolve_data(rev, plugin="auto", target="stars", log_fn=logs.append)
    r2 = importers.resolve_data(rev, plugin="auto", target="stars", log_fn=logs.append)
    assert r1.imported and not r1.reused and r2.imported and r2.reused
    assert sum("--plugin tabular" in ln for ln in logs) == 2


def test_reports_show_a_data_file_under_the_home_folder_without_the_user_name(
    tmp_path, monkeypatch
):
    from dlnet import design_run

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "somebody")
    assert design_run._shown_path(tmp_path / "somebody" / "data" / "a b.csv") == "~/data/a b.csv"
    assert design_run._shown_path("data/x.csv") == "data/x.csv"
    assert design_run._shown_path("/srv/x.csv") == "/srv/x.csv"


# --- What an exported package does with its own copies of the modules, and two readers of a table ---


def test_the_copies_in_a_package_read_a_table_with_and_without_a_time_column(tmp_path, monkeypatch):
    """`inference.py` of a package has no `dlnet` around it: it imports `core` and `tabular_time` next to it."""
    import importlib.util

    csv = tmp_path / "sales.csv"
    dates = pd.date_range("2024-01-01", periods=60).strftime("%Y-%m-%d")
    pd.DataFrame({"date": dates, "x": np.arange(60.0), "sales": np.arange(60.0) * 2}).to_csv(
        csv, index=False
    )
    here = Path(inference.__file__).parent
    monkeypatch.syspath_prepend(str(here))
    spec = importlib.util.spec_from_file_location("inference_copy", here / "inference.py")
    copy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(copy)
    for extra in ([], ["--time", "date"]):
        argv = ["design", "--data", str(csv), "--target", "sales", "--plugin", "tabular", *extra]
        data = plugins.get_plugin("tabular").prepare(cli.build_parser().parse_args(argv))
        meta = {k: data[k] for k in ("task", "classes", "preprocess")}
        cfg = {"plugin": "tabular", "data": {}}
        X = copy.prepare_input(meta, cfg, str(csv))
        assert X.shape[0] == 60
        assert torch.equal(X, inference.prepare_input(meta, cfg, str(csv)))
    for name in ("core", "tabular_time"):
        sys.modules.pop(name, None)


def test_a_workbook_is_a_file_type_design_accepts_and_the_page_shows_its_columns(tmp_path):
    from types import SimpleNamespace

    from dlnet import ui_routes
    from dlnet.cli_tools import check_design_inputs

    book = tmp_path / "t.xlsx"
    pd.DataFrame({"a": [1, 2], "y": [3, 4]}).to_excel(book, index=False)
    check_design_inputs(SimpleNamespace(data=str(book), target=None, plugin="auto"))
    ws = SimpleNamespace(path=lambda p, must_exist: tmp_path / p, private=lambda p: False)
    app = SimpleNamespace(ws=ws)
    assert ui_routes._api_table(app, {"path": "t.xlsx"}, {}) == {"columns": ["a", "y"]}
    shown = ui_routes._api_table(app, {"path": "t.xlsx", "column": "y"}, {})
    assert shown["sample"] == {"rows": 2, "distinct": 2, "sample": ["3", "4"]}
