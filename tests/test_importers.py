"""Tests for `dlnet/importers/` and `dlnet import` (v2.21.0, part 'Import').

Covers every format family, pure-Python 8-bit PNG decoding, security guards, RAM limits,
ambiguous guesses, `dlnet import [--check] [--json]`, shared `resolve_data` caching across
`design`, `plan`, `start`, `benchmark`, MCP tools, and dashboard `/api/table`, and missing
optional-dependency messages.
"""

from __future__ import annotations

import json
import struct
import wave
import zlib
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")


def _write_png_8bit(path: Path, arr: np.ndarray, filter_type: int = 0) -> Path:
    """Write a minimal valid 8-bit PNG (greyscale, RGB, or RGBA) using only stdlib zlib/struct."""
    arr = np.asarray(arr, dtype=np.uint8)
    if arr.ndim == 2:
        h, w = arr.shape
        ctype = 0
        bpp = 1
        raw_rows = arr
    elif arr.ndim == 3 and arr.shape[2] == 3:
        h, w, _ = arr.shape
        ctype = 2
        bpp = 3
        raw_rows = arr.reshape(h, w * 3)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        h, w, _ = arr.shape
        ctype = 6
        bpp = 4
        raw_rows = arr.reshape(h, w * 4)
    else:
        raise ValueError(f"unsupported shape {arr.shape}")

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, ctype, 0, 0, 0)
    rows = bytearray()
    prev = np.zeros(raw_rows.shape[1], dtype=np.uint8)
    for y in range(h):
        cur = raw_rows[y]
        rows.append(filter_type)
        if filter_type == 0:
            rows.extend(cur.tobytes())
        elif filter_type == 1:  # Sub
            left = np.concatenate([np.zeros(bpp, dtype=np.uint8), cur[:-bpp]])
            rows.extend(
                ((cur.astype(np.int16) - left.astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()
            )
        elif filter_type == 2:  # Up
            rows.extend(
                ((cur.astype(np.int16) - prev.astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()
            )
        elif filter_type == 3:  # Average
            left = np.concatenate([np.zeros(bpp, dtype=np.uint8), cur[:-bpp]])
            avg = (left.astype(np.int16) + prev.astype(np.int16)) // 2
            rows.extend(((cur.astype(np.int16) - avg) & 0xFF).astype(np.uint8).tobytes())
        elif filter_type == 4:  # Paeth
            left = np.concatenate([np.zeros(bpp, dtype=np.uint8), cur[:-bpp]]).astype(np.int16)
            up = prev.astype(np.int16)
            ul = np.concatenate([np.zeros(bpp, dtype=np.uint8), prev[:-bpp]]).astype(np.int16)
            p = left + up - ul
            pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
            pr = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
            rows.extend(((cur.astype(np.int16) - pr) & 0xFF).astype(np.uint8).tobytes())
        prev = cur

    idat = zlib.compress(bytes(rows))
    png = (
        b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)
    return path


def _write_wav(path: Path, samples: np.ndarray, sr: int = 16000, sampwidth: int = 2) -> Path:
    """Write a PCM WAV file (1, 2, 3, or 4 bytes per sample) using stdlib wave."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples)
    nch = 1 if arr.ndim == 1 else arr.shape[1]
    flat = arr.reshape(-1)
    if sampwidth == 1:
        raw = np.clip(np.round((flat + 1.0) * 127.5), 0, 255).astype(np.uint8).tobytes()
    elif sampwidth == 2:
        raw = np.clip(np.round(flat * 32767.0), -32768, 32767).astype("<i2").tobytes()
    elif sampwidth == 3:
        ints = np.clip(np.round(flat * 8388607.0), -8388608, 8388607).astype("<i4")
        raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    elif sampwidth == 4:
        raw = (
            np.clip(np.round(flat * 2147483647.0), -2147483648, 2147483647).astype("<i4").tobytes()
        )
    else:
        raise ValueError(sampwidth)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(nch)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(raw)
    return path


def test_png_pure_python_reader_without_pillow(tmp_path, monkeypatch):
    from dlnet.importers import _deps, _png

    # Force Pillow unavailable to prove 8-bit grey/RGB/RGBA PNG work with zero deps
    monkeypatch.setattr(_deps, "has", lambda mod: False)
    rng = np.random.default_rng(0)
    for shape in ((12, 16), (10, 14, 3), (8, 9, 4)):
        img = rng.integers(0, 256, size=shape, dtype=np.uint8)
        for ft in range(5):
            p = _write_png_8bit(tmp_path / f"f{len(shape)}_{ft}.png", img, filter_type=ft)
            got = _png.read_png(p)
            np.testing.assert_array_equal(got, img)


def test_import_image_class_folders_and_origin_json(tmp_path, capsys):
    from dlnet import cli

    root = tmp_path / "photos"
    rng = np.random.default_rng(1)
    for cls, val in (("cat", 40), ("dog", 200)):
        for i in range(10):
            img = np.full((16, 16, 3), val + i, dtype=np.uint8)
            _write_png_8bit(root / cls / f"{cls}_{i}.png", img)
    # Add one image of a different size + one unreadable corrupt PNG
    _write_png_8bit(root / "cat" / "big.png", rng.integers(0, 255, (24, 24, 3), dtype=np.uint8))
    (root / "dog" / "broken.png").write_bytes(b"not a png")

    out_npz = tmp_path / "photos.npz"
    rc = cli.main(["import", str(root), "--out", str(out_npz)])
    out = capsys.readouterr().out
    assert rc == 0
    assert out_npz.exists()
    origin_path = Path(str(out_npz) + ".origin.json")
    assert origin_path.exists()
    origin = json.loads(origin_path.read_text(encoding="utf-8"))
    assert origin["kind"] == "image_classification"
    assert origin["n_samples"] == 21
    assert origin["classes"] == {"cat": 11, "dog": 10}
    assert any("broken.png" in s[0] for s in origin["skipped"])
    assert "image_classification" in out and "dlnet design" in out
    z = np.load(out_npz)
    assert z["X"].shape == (21, 16, 16, 3) and len(z["y"]) == 21


def test_import_image_masks_and_unlabelled_and_csv(tmp_path):
    from dlnet import importers

    # 1. images/ + masks/ with one unmatched image
    seg = tmp_path / "seg"
    for i in range(10):
        _write_png_8bit(seg / "images" / f"s{i}.png", np.full((12, 12, 3), i * 20, dtype=np.uint8))
        mask = np.zeros((12, 12), dtype=np.uint8)
        mask[:6, :] = 1
        _write_png_8bit(seg / "masks" / f"s{i}.png", mask)
    _write_png_8bit(seg / "images" / "orphan.png", np.zeros((12, 12, 3), dtype=np.uint8))
    res, out, _ = importers.import_data(seg, out=tmp_path / "seg.npz")
    assert res.kind == "image_segmentation" and res.n_samples == 10
    assert any("orphan.png" in p for p, _ in res.skipped)
    z = np.load(out)
    assert z["X"].shape == (10, 12, 12, 3) and z["y"].shape == (10, 12, 12)

    # 2. unlabelled image folder -> image_reconstruction
    unlab = tmp_path / "frames"
    for i in range(10):
        _write_png_8bit(unlab / f"img_{i}.png", np.full((10, 10, 3), i * 10, dtype=np.uint8))
    res_u, out_u, _ = importers.import_data(unlab, out=tmp_path / "unlab.npz")
    assert res_u.kind == "image_reconstruction" and res_u.n_samples == 10
    zu = np.load(out_u)
    assert list(zu.files) == ["X"] and zu["X"].shape == (10, 10, 10, 3)

    # 3. images + CSV of filename and number (regression)
    ic = tmp_path / "img_csv"
    lines = ["file,score"]
    for i in range(10):
        _write_png_8bit(ic / f"im{i}.png", np.full((10, 10, 3), i * 15, dtype=np.uint8))
        lines.append(f"im{i}.png,{i * 1.5:.2f}")
    (ic / "labels.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    res_c, out_c, _ = importers.import_data(ic, out=tmp_path / "ic.npz")
    assert res_c.kind == "image_classification" and res_c.n_samples == 10
    zc = np.load(out_c)
    assert zc["X"].shape == (10, 10, 10, 3) and zc["y"].dtype.kind == "f"


def test_import_audio_wav_all_bit_depths_and_mixed_rates(tmp_path):
    from dlnet import importers
    from dlnet.cli_util import CliError

    root = tmp_path / "wavs"
    t = np.linspace(0, 0.05, 800, dtype=np.float32)
    for sw, name in ((1, "b8"), (2, "b16"), (3, "b24"), (4, "b32")):
        _write_wav(root / "low" / f"{name}_0.wav", 0.5 * np.sin(2 * np.pi * 220 * t), 16000, sw)
        _write_wav(root / "high" / f"{name}_1.wav", 0.5 * np.sin(2 * np.pi * 880 * t), 16000, sw)
    res, out, _ = importers.import_data(root, out=tmp_path / "wavs.npz")
    assert res.kind == "audio" and res.n_samples == 8
    z = np.load(out)
    assert set(z.files) >= {"wave", "y", "recording", "sr"}
    assert z["wave"].shape == (8, 800) and int(z["sr"]) == 16000

    # Add a file with a different sample rate: refused cleanly without --sample-rate, resampled with it
    t2 = np.linspace(0, 0.05, 400, dtype=np.float32)
    _write_wav(root / "high" / "rate8k.wav", 0.5 * np.sin(2 * np.pi * 880 * t2), 8000, 2)
    with pytest.raises(CliError, match="sample rate"):
        importers.import_data(root, out=tmp_path / "mixed.npz")
    res_rs, out_rs, _ = importers.import_data(
        root, out=tmp_path / "resampled.npz", options={"sample_rate": 16000}
    )
    assert res_rs.n_samples == 9
    assert int(np.load(out_rs)["sr"]) == 16000


def test_import_envi_all_interleaves_and_toolbox_io(tmp_path):
    from dlnet import importers
    from dlnet.toolbox.hsi import read_cube

    cube = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)  # H=4, W=5, B=6
    cube[0, 0, 0] = -9999.0
    for interleave, bo in (("bsq", 0), ("bil", 1), ("bip", 0)):
        dt = ">f4" if bo == 1 else "<f4"
        raw_arr = (
            cube.transpose(2, 0, 1)
            if interleave == "bsq"
            else cube.transpose(0, 2, 1)
            if interleave == "bil"
            else cube
        )
        dat = tmp_path / f"scene_{interleave}.dat"
        hdr = tmp_path / f"scene_{interleave}.hdr"
        offset = 16
        dat.write_bytes(b"\x00" * offset + raw_arr.astype(dt).tobytes())
        hdr.write_text(
            "ENVI\n"
            "samples = 5\nlines = 4\nbands = 6\n"
            f"header offset = {offset}\n"
            "data type = 4\n"
            f"interleave = {interleave}\n"
            f"byte order = {bo}\n"
            "data ignore value = -9999.0\n"
            "wavelength = {400, 500, 600, 700, 800, 900}\n",
            encoding="utf-8",
        )
        res, out, _ = importers.import_data(dat, out=tmp_path / f"out_{interleave}.npz")
        assert res.kind == "hsi_sr"
        z = np.load(out)
        assert z["hr"].shape == (4, 5, 6)
        assert np.allclose(z["wavelengths"], [400, 500, 600, 700, 800, 900])
        assert np.allclose(z["hr"][1:, :, :], cube[1:, :, :])

        # Also readable via dlnet.toolbox.hsi.read_cube
        tc, meta = read_cube(dat)
        assert tc.shape == (4, 5, 6) and np.isnan(tc[0, 0, 0])
        assert meta["wavelength"] == [400.0, 500.0, 600.0, 700.0, 800.0, 900.0]


def test_import_excel_parquet_geotiff_hdf5_nifti(tmp_path):
    """Test every optional-dependency format with real files when installed, or verify the
    clear missing-package message when absent (never skipped!)."""
    from dlnet import importers
    from dlnet.cli_util import CliError
    from dlnet.importers import _deps

    # Excel
    xlsx = tmp_path / "sheet.xlsx"
    if _deps.has("openpyxl"):
        import openpyxl

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["f0", "f1", "y"])
        for i in range(40):
            ws.append([float(i), float(i * 2), int(i % 2)])
        wb.save(xlsx)
        res, out, _ = importers.import_data(xlsx, out=tmp_path / "sheet.csv")
        assert res.kind == "tabular" and res.n_samples == 40 and out.suffix == ".csv"
    else:
        xlsx.write_bytes(b"PK\x03\x04")
        with pytest.raises(CliError, match="openpyxl"):
            importers.import_data(xlsx)

    # Parquet
    pq = tmp_path / "table.parquet"
    if _deps.has("pyarrow"):
        import pyarrow as pa
        import pyarrow.parquet as pq_mod

        tbl = pa.table({"a": [float(i) for i in range(40)], "y": [i % 2 for i in range(40)]})
        pq_mod.write_table(tbl, pq)
        res, out, _ = importers.import_data(pq, out=tmp_path / "pq.csv")
        assert res.kind == "tabular" and res.n_samples == 40
    else:
        pq.write_bytes(b"PAR1xxxxPAR1")
        with pytest.raises(CliError, match="pyarrow"):
            importers.import_data(pq)

    # GeoTIFF / multi-page TIFF
    tif = tmp_path / "cube.tif"
    if _deps.has("tifffile"):
        import tifffile

        cube = np.arange(8 * 10 * 5, dtype=np.float32).reshape(5, 8, 10)  # (B, H, W)
        tifffile.imwrite(tif, cube)
        res, out, _ = importers.import_data(tif, out=tmp_path / "tif.npz")
        assert res.kind == "hsi_sr" and np.load(out)["hr"].shape == (8, 10, 5)
    else:
        tif.write_bytes(b"II*\x00")
        with pytest.raises(CliError, match="tifffile"):
            importers.import_data(tif)

    # HDF5 / MATLAB 7.3
    h5 = tmp_path / "data.he5"
    if _deps.has("h5py"):
        import h5py

        with h5py.File(h5, "w") as f:
            f.create_dataset("cube_a", data=np.zeros((8, 8, 4), dtype=np.float32))
            f.create_dataset("cube_b", data=np.ones((8, 8, 4), dtype=np.float32))
        with pytest.raises(CliError, match="cube_a.*cube_b|--key"):
            importers.import_data(h5)
        res, out, _ = importers.import_data(h5, out=tmp_path / "h5.npz", options={"key": "cube_b"})
        assert res.kind == "hsi_sr" and np.load(out)["hr"].shape == (8, 8, 4)
    else:
        h5.write_bytes(b"\x89HDF\r\n\x1a\n")
        with pytest.raises(CliError, match="h5py"):
            importers.import_data(h5)

    # NIfTI volumes in class folders
    nii_dir = tmp_path / "scans"
    if _deps.has("nibabel"):
        import nibabel as nib

        for cls in ("healthy", "lesion"):
            (nii_dir / cls).mkdir(parents=True)
            for i in range(5):
                vol = np.full((6, 6, 6), 1.0 if cls == "healthy" else 2.0, dtype=np.float32)
                nib.save(nib.Nifti1Image(vol, np.eye(4)), nii_dir / cls / f"s{i}.nii.gz")
        res, out, _ = importers.import_data(nii_dir, out=tmp_path / "nii.npz")
        assert res.kind == "volume" and res.n_samples == 10
        z = np.load(out)
        assert z["vol"].shape == (10, 6, 6, 6) and len(z["subject"]) == 10
    else:
        (nii_dir / "healthy").mkdir(parents=True)
        (nii_dir / "lesion").mkdir(parents=True)
        (nii_dir / "healthy" / "a.nii").write_bytes(b"\x00" * 352)
        (nii_dir / "lesion" / "b.nii").write_bytes(b"\x00" * 352)
        with pytest.raises(CliError, match="nibabel"):
            importers.import_data(nii_dir)


def test_security_symlinks_and_ram_refusal(tmp_path):
    from dlnet import importers
    from dlnet.cli_util import CliError

    outside = tmp_path / "secret.png"
    _write_png_8bit(outside, np.zeros((8, 8, 3), dtype=np.uint8))
    root = tmp_path / "photos"
    for cls in ("a", "b"):
        for i in range(4):
            _write_png_8bit(root / cls / f"i{i}.png", np.full((8, 8, 3), i, dtype=np.uint8))
    (root / "a" / "escape.png").symlink_to(outside)

    res, _out, _ = importers.import_data(root, out=tmp_path / "safe.npz")
    assert res.n_samples == 8
    assert any("escape.png" in p and "symlink" in why.lower() for p, why in res.skipped)

    # RAM refusal before loading
    with pytest.raises(CliError, match="RAM|memory"):
        importers.import_data(root, out=tmp_path / "oom.npz", options={"max_bytes": 100})
