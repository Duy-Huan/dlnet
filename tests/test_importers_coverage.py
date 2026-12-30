"""Branch-complete unit tests for every module of `dlnet/importers/` and tabular `--time`."""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_importers import _write_png_8bit, _write_wav

from dlnet import cli, importers, plugins
from dlnet.cli_util import CliError
from dlnet.importers import _deps, _png, audio, base, envi, geotiff, hdf5, images, nifti, tables

# ------------------------------------------------------------------ base.py


def test_base_utilities_ram_walk_writers_and_commands(tmp_path, monkeypatch):
    assert base.format_bytes(512) == "512 B"
    assert base.format_bytes(2048) == "2.0 KB"
    assert base.format_bytes(2 * 1024**2) == "2.0 MB"
    assert base.format_bytes(2 * 1024**3) == "2.00 GB"

    # /proc/meminfo fallback
    orig_read = Path.read_text

    def bad_meminfo(self, *a, **kw):
        if str(self) == "/proc/meminfo":
            raise OSError("no proc")
        return orig_read(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", bad_meminfo)
    assert base.available_ram_bytes() == base.DEFAULT_FALLBACK_RAM
    monkeypatch.setattr(Path, "read_text", orig_read)
    assert base.ram_limit_bytes({"max_ram_mb": 10}) == 10 * 1024 * 1024

    # parse_size
    assert base.parse_size(None, 2) is None
    assert base.parse_size("32x48", 2) == (32, 48)
    assert base.parse_size("8,16,16", 3) == (8, 16, 16)
    with pytest.raises(CliError, match="HxW"):
        base.parse_size("bad", 2)
    with pytest.raises(CliError, match="DxHxW"):
        base.parse_size("10x10", 3)

    # value_range_of
    assert base.value_range_of(np.array([], dtype=np.float32)) is None
    assert base.value_range_of(np.array(["a", "b"])) is None
    assert base.value_range_of(np.array([np.nan, np.nan], dtype=np.float32)) is None
    assert base.value_range_of(np.array([1.0, np.nan, 5.0], dtype=np.float32)) == (1.0, 5.0)

    # safe_walk_files: broken symlink, valid internal symlink, symlink dir cycle, OSError
    root = tmp_path / "walk"
    (root / "sub").mkdir(parents=True)
    f1 = root / "sub" / "a.txt"
    f1.write_text("hi", encoding="utf-8")
    (root / "broken.txt").symlink_to(root / "missing.txt")
    (root / "inside_link.txt").symlink_to(f1)
    (root / "sub" / "loop").symlink_to(root)
    skipped: list[tuple[str, str]] = []
    got = base.safe_walk_files(root, skipped, exts={".txt"}, workspace_root=tmp_path)
    assert len(got) == 2  # a.txt + inside_link.txt
    assert any("broken symlink" in why for _, why in skipped)
    assert any("cycle" in why for _, why in skipped)
    skipped_nr: list[tuple[str, str]] = []
    assert len(base.safe_walk_files(root, skipped_nr, recursive=False)) == 1
    # Unlistable directory
    skipped_err: list[tuple[str, str]] = []
    assert base.safe_walk_files(tmp_path / "no_such_dir", skipped_err) == []
    assert skipped_err

    # Deterministic .npz sha256 + atomic cleanup on error
    a1, a2 = tmp_path / "d1.npz", tmp_path / "d2.npz"
    base.write_npz_deterministic(a1, {"X": np.arange(6, dtype=np.float32)})
    base.write_npz_deterministic(a2, {"X": np.arange(6, dtype=np.float32)})
    assert base.sha256_file(a1) == base.sha256_file(a2)
    with pytest.raises(ValueError):
        base.write_npz_deterministic(
            tmp_path / "fail.npz", {"X": np.array([object()], dtype=object)}
        )
    assert not (tmp_path / "fail.npz").exists()

    class _BadDF:
        def to_csv(self, *a, **kw):
            raise RuntimeError("disk")

    with pytest.raises(RuntimeError):
        base.write_csv_atomic(tmp_path / "fail.csv", _BadDF())
    assert not (tmp_path / "fail.csv").exists()

    # next_command_for all branches
    assert "--time date" in base.next_command_for(
        "tabular", Path("x.csv"), {"target": "y", "time_column": "date"}
    )
    assert "--gt gt.mat" in base.next_command_for("hsi", Path("c.npz"), {"gt_file": "gt.mat"})
    assert "--plugin hsi_sr" in base.next_command_for("hsi_sr", Path("c.npz"), {})
    assert "--plugin forecasting" in base.next_command_for("forecasting", Path("s.npz"), {})
    assert "--plugin text" in base.next_command_for("text", Path("t.npz"), {})
    assert "--budget 5m" in base.next_command_for("image_classification", Path("i.npz"), {})


# ------------------------------------------------------------------ _png.py


def test_png_all_branches_and_pillow_fallback(tmp_path, monkeypatch):
    # png_ihdr errors
    assert _png.png_ihdr(tmp_path / "missing.png") is None
    zdim = tmp_path / "zdim.png"
    zdim.write_bytes(
        _png.PNG_SIG + struct.pack(">I4sIIBBBBB", 13, b"IHDR", 0, 4, 8, 2, 0, 0, 0) + b"\x00" * 4
    )
    assert _png.png_ihdr(zdim) is None

    # Unsupported filter type, unknown ancillary chunk, zip bomb, truncated IDAT, 16-bit PNG
    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", 2, 2, 8, 0, 0, 0, 0)
    bad_flt = tmp_path / "bad_flt.png"
    bad_flt.write_bytes(
        _png.PNG_SIG
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"tEXt", b"k\x00v")
        + _chunk(b"IDAT", zlib.compress(b"\x09\x00\x00\x00\x00\x00"))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="filter type"):
        _png.read_png(bad_flt)

    bomb = tmp_path / "bomb.png"
    bomb.write_bytes(
        _png.PNG_SIG + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", zlib.compress(b"\x00" * 100))
    )
    with pytest.raises(ValueError, match="larger than declared"):
        _png.read_png(bomb)

    short_idat = tmp_path / "short_idat.png"
    short_idat.write_bytes(
        _png.PNG_SIG
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(b"\x00\x01"))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(ValueError, match="truncated"):
        _png.read_png(short_idat)

    # 16-bit PNG raises NotImplementedError in pure-Python decoder -> Pillow handles it
    ihdr16 = struct.pack(">IIBBBBB", 2, 2, 16, 0, 0, 0, 0)
    p16 = tmp_path / "bit16.png"
    p16.write_bytes(
        _png.PNG_SIG
        + _chunk(b"IHDR", ihdr16)
        + _chunk(b"IDAT", zlib.compress(b"\x00\x00\x01\x00\x02\x00\x00\x03\x00\x04"))
        + _chunk(b"IEND", b"")
    )
    with pytest.raises(NotImplementedError):
        _png.read_png(p16)

    if _deps.has("PIL"):
        from PIL import Image

        arr16 = _png.read_image(p16)
        assert arr16.shape == (2, 2) and arr16.dtype == np.float32
        jpg = tmp_path / "photo.jpg"
        Image.fromarray(np.full((8, 10, 3), 120, dtype=np.uint8)).save(jpg)
        assert _png.image_header_shape(jpg) == (8, 10, 3)
        assert _png.read_image(jpg).shape == (8, 10, 3)
        bad_jpg = tmp_path / "bad.jpg"
        bad_jpg.write_bytes(b"not a jpeg")
        assert _png.image_header_shape(bad_jpg) is None

    # Without Pillow, non-PNG header returns None
    monkeypatch.setattr(_deps, "has", lambda _m: False)
    assert _png.image_header_shape(tmp_path / "missing.jpg") is None

    # Same-size no-ops and 2D/float bilinear resize
    g = np.arange(16, dtype=np.float32).reshape(4, 4)
    assert _png.align_image(g, (4, 4), mode="resize").shape == (4, 4)
    assert _png.align_image(g, (6, 6), mode="resize").dtype == np.float32
    assert _png.align_image(g, (4, 4), mode="resize", is_mask=True).shape == (4, 4)
    assert _png.align_image(g, (4, 4), mode="crop").shape == (4, 4)


# ------------------------------------------------------------------ audio.py


def test_audio_all_branches(tmp_path):
    with pytest.raises(ValueError, match="sample width"):
        audio._decode_pcm(b"\x00" * 10, 5, 1)
    assert audio._align_length(np.zeros((10, 1), dtype=np.float32), 6).shape == (6, 1)
    assert audio.sniff(tmp_path / "not_a_dir") == []

    f = tmp_path / "file.txt"
    f.write_text("x")
    with pytest.raises(CliError, match="expected a folder"):
        audio.read(f, {})

    root = tmp_path / "wav_edges"
    _write_wav(root / "a" / "s1.wav", np.zeros(400, dtype=np.float32), 8000, 2)
    _write_wav(
        root / "a" / "s2.wav", np.zeros((600, 2), dtype=np.float32), 8000, 2
    )  # stereo + longer
    (root / "a" / "corrupt.wav").write_bytes(b"RIFFbad")
    _write_wav(root / "b" / "s3.wav", np.zeros(200, dtype=np.float32), 8000, 2)
    (root / "link_cls").symlink_to(root / "a")

    res = audio.read(root, {})
    assert res.n_samples == 3 and "channels" in res.choices and "length" in res.choices
    assert any("link_cls" in p for p, _ in res.skipped)
    assert any("corrupt.wav" in p for p, _ in res.skipped)

    with pytest.raises(CliError, match="--sample-rate"):
        audio.read(root, {"sample_rate": -1})
    with pytest.raises(CliError, match="--duration"):
        audio.read(root, {"duration": 0})

    # <2 classes
    one = tmp_path / "one_cls"
    _write_wav(one / "only" / "a.wav", np.zeros(100, dtype=np.float32), 8000, 2)
    with pytest.raises(CliError, match="at least 2"):
        audio.read(one, {})


# ------------------------------------------------------------------ envi.py & geotiff.py & hdf5.py


def test_envi_all_branches(tmp_path):
    assert envi._parse_value("{}") == []
    assert envi._parse_value("{B1, B2}") == ["B1", "B2"]
    assert envi._is_envi_hdr(tmp_path / "no.hdr") is False
    assert envi.find_pair(tmp_path) is None
    bad_hdr = tmp_path / "not_envi.hdr"
    bad_hdr.write_text("NOTENVI\n")
    assert envi.find_pair(bad_hdr) is None

    # .dat.hdr naming + no wavelengths + no ignore value + --gt valid & missing
    dat = tmp_path / "img.dat"
    hdr = tmp_path / "img.dat.hdr"
    arr = np.arange(2 * 3 * 4, dtype="<i2").reshape(4, 2, 3)  # BSQ: B=4, H=2, W=3
    dat.write_bytes(arr.tobytes())
    hdr.write_text(
        "ENVI\nsamples = 3\nlines = 2\nbands = 4\ndata type = 2\ninterleave = bsq\ndata ignore value = bad\n"
    )
    assert envi.find_pair(hdr) == (dat, hdr)
    gt = tmp_path / "gt.npy"
    np.save(gt, np.zeros((2, 3), dtype=np.int64))
    res = envi.read(hdr, {"gt": str(gt)})
    assert res.kind == "hsi" and "valid_mask" not in (res.arrays or {})
    with pytest.raises(CliError, match="file not found"):
        envi.read(hdr, {"gt": str(tmp_path / "nope.npy")})

    # Header without binary file
    orphan_hdr = tmp_path / "orphan.hdr"
    orphan_hdr.write_text("ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 1\n")
    assert envi.find_pair(orphan_hdr) is None
    with pytest.raises(CliError, match="no matching ENVI"):
        envi.read(orphan_hdr, {})
    with pytest.raises(ValueError, match="cannot find ENVI"):
        envi.read_envi_cube(orphan_hdr)

    # Error validation in header fields
    for text, match in (
        ("ENVI\nsamples = 2\n", "missing or invalid"),
        ("ENVI\nsamples = 0\nlines = 2\nbands = 2\ndata type = 1\n", "positive"),
        ("ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 99\n", "unsupported ENVI data type"),
        (
            "ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 1\ninterleave = xyz\n",
            "unsupported interleave",
        ),
        ("ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 1\nbyte order = 5\n", "byte order"),
        (
            "ENVI\nsamples = 2\nlines = 2\nbands = 2\ndata type = 1\nheader offset = -1\n",
            "negative",
        ),
    ):
        hdr.write_text(text)
        with pytest.raises(ValueError, match=match):
            envi.read_envi_cube(dat)

    # Toolbox read_cube with extra sidecar JSON header on ENVI
    hdr.write_text("ENVI\nsamples = 3\nlines = 2\nbands = 4\ndata type = 2\ninterleave = bsq\n")
    side = tmp_path / "extra.json"
    side.write_text(json.dumps({"sensor": "test"}))
    from dlnet.toolbox.hsi import read_cube

    c, m = read_cube(dat, header=side)
    assert c.shape == (2, 3, 4) and m["sensor"] == "test"


def test_geotiff_and_hdf5_all_branches(tmp_path):
    if _deps.has("tifffile"):
        import tifffile

        # (H, W, B) kept + NaN replaced + --gt valid & missing
        hw_b = np.ones((10, 10, 3), dtype=np.float32)
        hw_b[0, 0, 0] = np.nan
        t1 = tmp_path / "hwb.tif"
        tifffile.imwrite(t1, hw_b)
        gt = tmp_path / "gt.npy"
        np.save(gt, np.zeros((10, 10), dtype=np.int64))
        res = geotiff.read(t1, {"gt": str(gt)})
        assert res.kind == "hsi" and res.warnings
        assert geotiff.read(t1, {"as_kind": "image_reconstruction"}).kind == "image_reconstruction"
        with pytest.raises(CliError, match="file not found"):
            geotiff.read(t1, {"gt": str(tmp_path / "missing.npy")})
        # Corrupt TIFF
        bad = tmp_path / "bad.tif"
        bad.write_bytes(b"not a tiff")
        with pytest.raises(CliError, match="cannot read TIFF"):
            geotiff.read(bad, {})
        # 5D TIFF refused
        with pytest.raises(CliError, match="5 dimensions"):
            geotiff._normalize_cube(np.zeros((1, 2, 3, 4, 5)), {})

    assert hdf5.is_hdf5_file(tmp_path) is False
    if _deps.has("h5py"):
        import h5py

        # Corrupt HDF5
        bad_h5 = tmp_path / "bad.h5"
        bad_h5.write_bytes(b"nope")
        with pytest.raises(CliError, match="cannot open as HDF5"):
            hdf5.read(bad_h5, {})

        # Empty HDF5
        empty_h5 = tmp_path / "empty.h5"
        with h5py.File(empty_h5, "w") as f:
            f.create_dataset("txt", data=np.array([b"abc"]))
        with pytest.raises(CliError, match="no numeric datasets"):
            hdf5.read(empty_h5, {})

        # >20 datasets formatting, unknown key, --gt-key valid & invalid, --gt valid & invalid, 4D & 1D & NaN
        many = tmp_path / "many.h5"
        with h5py.File(many, "w") as f:
            for i in range(22):
                f.create_dataset(f"d{i}", data=np.zeros((4, 4, 3), dtype=np.float32))
            nan_cube = np.ones((4, 4, 3), dtype=np.float32)
            nan_cube[0, 0, 0] = np.nan
            f.create_dataset("nan_c", data=nan_cube)
            f.create_dataset("gt", data=np.zeros((4, 4), dtype=np.int64))
            f.create_dataset("stack4", data=np.zeros((5, 4, 4, 3), dtype=np.float32))
            f.create_dataset("vec1", data=np.zeros((10,), dtype=np.float32))
        with pytest.raises(CliError, match="more"):
            hdf5.read(many, {})
        with pytest.raises(CliError, match="not found"):
            hdf5.read(many, {"key": "nope"})
        with pytest.raises(CliError, match="not found"):
            hdf5.read(many, {"key": "nan_c", "gt_key": "nope"})
        r_gt = hdf5.read(many, {"key": "nan_c", "gt_key": "gt"})
        assert r_gt.kind == "hsi" and "gt" in (r_gt.arrays or {}) and r_gt.warnings
        gt_f = tmp_path / "gt.npy"
        np.save(gt_f, np.zeros((4, 4), dtype=np.int64))
        assert hdf5.read(many, {"key": "nan_c", "gt": str(gt_f)}).kind == "hsi"
        with pytest.raises(CliError, match="file not found"):
            hdf5.read(many, {"key": "nan_c", "gt": str(tmp_path / "nope.npy")})
        assert hdf5.read(many, {"key": "stack4"}).kind == "image_reconstruction"
        assert hdf5.read(many, {"key": "stack4", "as_kind": "hsi_sr"}).kind == "hsi_sr"
        with pytest.raises(CliError, match="not a 2D series"):
            hdf5.read(many, {"key": "vec1"})


# ------------------------------------------------------------------ images.py & nifti.py & tables.py


def test_images_nifti_tables_and_registry_branches(tmp_path, monkeypatch):
    # images.py: non-coco JSON, RGB mask, unmatched mask, bad CSVs, mixed channels, symlink dir
    non_coco = tmp_path / "other.json"
    non_coco.write_text('{"foo": 1}')
    assert images._is_coco_json(non_coco) is False
    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"images": [broken "annotations":')
    assert images._is_coco_json(bad_json) is False
    assert images._find_mask_pair_dirs(non_coco) is None
    assert images._find_image_csv(non_coco) is None

    # Image masks with RGB mask, unmatched mask, mismatched size, corrupt mask
    seg = tmp_path / "seg2"
    _write_png_8bit(seg / "img" / "a.png", np.full((10, 10), 50, dtype=np.uint8))  # grey
    _write_png_8bit(
        seg / "img" / "b.png", np.full((12, 12, 3), 80, dtype=np.uint8)
    )  # RGB diff size
    rgb_mask = np.zeros((8, 8, 3), dtype=np.uint8)
    rgb_mask[:4, :, 0] = 255
    _write_png_8bit(seg / "label" / "a.png", rgb_mask)
    (seg / "label" / "b.png").write_bytes(b"corrupt")
    _write_png_8bit(seg / "label" / "extra_mask.png", np.zeros((8, 8), dtype=np.uint8))
    res_seg = images.read(seg, {}, importer_name="image_masks")
    assert res_seg.n_samples == 1 and any("extra_mask" in p for p, _ in res_seg.skipped)
    assert any("unreadable mask" in why for _, why in res_seg.skipped)
    assert images._mask_to_int2d(np.zeros((4, 4, 1), dtype=np.uint8)).shape == (4, 4)

    # Mask errors: no pairs, no matching stems, all corrupt
    empty_seg = tmp_path / "empty_seg"
    empty_seg.mkdir()
    with pytest.raises(CliError, match="paired folders"):
        images.read(empty_seg, {}, importer_name="image_masks")
    (empty_seg / "images").mkdir()
    (empty_seg / "masks").mkdir()
    _write_png_8bit(empty_seg / "images" / "x.png", np.zeros((8, 8), dtype=np.uint8))
    _write_png_8bit(empty_seg / "masks" / "y.png", np.zeros((8, 8), dtype=np.uint8))
    with pytest.raises(CliError, match="no images"):
        images.read(empty_seg, {}, importer_name="image_masks")

    # Image folders errors
    bad_cls = tmp_path / "bad_cls"
    _write_png_8bit(bad_cls / "only" / "a.png", np.zeros((8, 8), dtype=np.uint8))
    (bad_cls / "link").symlink_to(bad_cls / "only")
    with pytest.raises(CliError, match="at least 2"):
        images.read(bad_cls, {}, importer_name="image_folders")
    with pytest.raises(CliError, match="bad --resize-mode"):
        images._pick_target_shape([bad_cls / "only" / "a.png"], {"resize_mode": "bad"})
    assert images._pick_target_shape([tmp_path / "nope.jpg"], {})[0] is None

    # Image CSV edge cases: int classes, string labels, NaN, missing image, errors
    ic = tmp_path / "ic2"
    _write_png_8bit(ic / "a.png", np.zeros((8, 8), dtype=np.uint8))
    _write_png_8bit(ic / "b.png", np.zeros((8, 8), dtype=np.uint8))
    (ic / "lab.csv").write_text("file,y\na.png,0\nb.png,1\nc.png,1\na.png,\n")
    r_ic = images.read(ic, {}, importer_name="image_csv")
    assert r_ic.n_samples == 2 and r_ic.classes == {"0": 1, "1": 1}
    (ic / "lab.csv").write_text("file,y\na.png,cat\nb.png,dog\n")
    r_ic2 = images.read(ic, {}, importer_name="image_csv")
    assert r_ic2.classes == {"cat": 1, "dog": 1}
    with pytest.raises(CliError, match="not in"):
        images.read(ic, {"target": "nope"}, importer_name="image_csv")
    (ic / "lab.csv").write_text("only_col\na.png\n")
    with pytest.raises(CliError, match="two columns"):
        images.read(ic, {}, importer_name="image_csv")
    (ic / "lab.csv").write_text("f,y\nnone.png,1\n")
    with pytest.raises(CliError, match="no column matches"):
        images.read(ic, {}, importer_name="image_csv")

    # NIfTI branches
    assert nifti._nifti_stem(Path("a.nii")) == "a"
    assert nifti._nifti_stem(Path("a.other")) == "a"
    if _deps.has("nibabel"):
        import nibabel as nib

        nd = tmp_path / "nii_edges"
        for cls in ("c0", "c1"):
            (nd / cls).mkdir(parents=True)
        v3 = np.ones((4, 4, 4), dtype=np.float32)
        v3[0, 0, 0] = np.nan
        v4 = np.ones((6, 6, 6, 2), dtype=np.float32)
        nib.save(nib.Nifti1Image(v3, np.eye(4)), nd / "c0" / "a.nii")
        nib.save(nib.Nifti1Image(v4, np.eye(4)), nd / "c1" / "b.nii.gz")
        (nd / "c1" / "bad.nii").write_bytes(b"corrupt")
        nib.save(
            nib.Nifti1Image(np.ones((4, 4), dtype=np.float32), np.eye(4)), nd / "c0" / "flat.nii"
        )
        (nd / "link_c").symlink_to(nd / "c0")
        rn = nifti.read(
            nd, {"size": "4x4x4", "resize_mode": "resize"}, importer_name="nifti_folders"
        )
        assert rn.n_samples == 2 and rn.warnings
        with pytest.raises(CliError, match="bad --resize-mode"):
            nifti.read(nd, {"resize_mode": "bad"}, importer_name="nifti_folders")
        with pytest.raises(CliError, match="expected a folder"):
            nifti.read(non_coco, {})

    # tables.py branches: date detection on datetime64, Excel multi-sheet, CSV preview, errors
    df_dt = pd.DataFrame({"d": pd.date_range("2025-01-01", periods=5), "x": [1, 2, 3, 4, 5]})
    assert tables.detect_date_columns(df_dt) == ["d"]
    assert tables.detect_text_columns(pd.DataFrame({"t": ["a b", "c d"]})) == []
    csv_ok = tmp_path / "ok.csv"
    csv_ok.write_text("a,b\n1,2\n3,4\n5,6\n")
    cols_p, df_p = tables.read_table_preview(csv_ok)
    assert cols_p == ["a", "b"] and len(df_p) == 3

    if _deps.has("openpyxl"):
        import openpyxl

        wb = openpyxl.Workbook()
        ws1 = wb.active
        ws1.title = "first"
        ws1.append(["a", "y"])
        ws1.append([None, None])  # blank row skipped
        ws1.append([1, 0])
        ws2 = wb.create_sheet("second")
        ws2.append(["p", "q"])
        ws2.append([9, 8])
        wb.create_sheet("empty")
        xl = tmp_path / "multi.xlsx"
        wb.save(xl)
        r_xl = tables.read(xl, {"target": "y"})
        assert r_xl.choices["other_sheets"] == ["second", "empty"]
        assert tables.read(xl, {"sheet": "second"}).n_samples == 1
        assert tables.read(xl, {"sheet": "1"}).n_samples == 1
        with pytest.raises(CliError, match="not found"):
            tables.read(xl, {"sheet": "missing"})
        with pytest.raises(CliError, match="sheet is empty"):
            tables.read(xl, {"sheet": "empty"})
        with pytest.raises(CliError, match="not a column"):
            tables.read(xl, {"target": "nope"})

    if _deps.has("pyarrow"):
        import pyarrow as pa
        import pyarrow.parquet as pq_mod

        bad_pq = tmp_path / "bad.parquet"
        bad_pq.write_bytes(b"nope")
        with pytest.raises(CliError, match="cannot read Parquet"):
            tables.read(bad_pq, {})
        empty_pq = tmp_path / "empty.parquet"
        pq_mod.write_table(pa.table({"a": pa.array([], type=pa.int64())}), empty_pq)
        cols_e, df_e = tables.read_table_preview(empty_pq)
        assert cols_e == ["a"] and len(df_e) == 0

    # Text / forecast CSV error branches
    num_only = tmp_path / "num.csv"
    num_only.write_text("a,b\n1,2\n3,4\n5,6\n")
    with pytest.raises(CliError, match="no text column"):
        importers.import_data(num_only, as_kind="text")
    with pytest.raises(CliError, match="only 3 time steps"):
        importers.import_data(num_only, as_kind="forecasting")
    with pytest.raises(CliError, match="needs --time"):
        importers.import_data(num_only, as_kind="forecasting", options={"series": "a"})
    with pytest.raises(CliError, match="not a column"):
        importers.import_data(num_only, as_kind="forecasting", options={"time": "nope"})
    with pytest.raises(CliError, match="not a column"):
        importers.import_data(num_only, as_kind="forecasting", options={"series": "nope"})
    with pytest.raises(CliError, match="not a column"):
        importers.import_data(num_only, as_kind="forecasting", options={"target": "nope"})
    with pytest.raises(CliError, match="not a column"):
        importers.import_data(num_only, as_kind="text", options={"text_col": "nope"})

    # importers/__init__.py branches: missing path, outside workspace, format_summary overflow, _cache_dir
    assert importers.sniff_all(tmp_path / "missing") == []
    assert "Inspect and import" in importers.undetected_message(tmp_path / "file.bin")
    assert "Inspect and import" in importers.ambiguous_message(tmp_path / "file.bin", [])
    with pytest.raises(CliError, match="not found"):
        importers.import_data(tmp_path / "missing")
    with pytest.raises(CliError, match="outside the workspace"):
        importers.import_data(num_only, workspace_root=tmp_path / "other_ws")
    with pytest.raises(CliError, match="outside the workspace"):
        importers.resolve_data(num_only, plugin="text", workspace=tmp_path / "other_ws")
    with pytest.raises(CliError, match="cannot import"):
        importers.import_data(num_only, as_kind="volume")

    # format_summary with >12 classes, >10 skipped, warnings
    big_res = base.ImportResult(
        kind="image_classification",
        importer="image_folders",
        output_format="npz",
        n_samples=20,
        shape_summary="(20, 4, 4)",
        classes={f"c{i}": 1 for i in range(15)},
        skipped=[(f"f{i}", "bad") for i in range(12)],
        warnings=["careful"],
        next_command="dlnet design --data x.npz",
    )
    txt = importers.format_summary(Path("src"), big_res, Path("x.npz"), Path("x.npz.origin.json"))
    assert "3 more" in txt and "2 more" in txt and "Warning: careful" in txt

    # _cache_dir with cwd workspace vs non-workspace tempdir
    monkeypatch.delenv("DLNET_WORKSPACE", raising=False)
    monkeypatch.chdir(tmp_path)
    assert "dlnet-imported" in str(importers._cache_dir(None))
    (tmp_path / "data").mkdir(exist_ok=True)
    assert importers._cache_dir(None) == tmp_path / "data" / "imported"

    # TabularPlugin duplicate --time option tolerated + tiny time-split error + missing target
    ap = argparse.ArgumentParser()
    ap.add_argument("--time")
    plugins.get_plugin("tabular").add_arguments(ap)
    tiny = tmp_path / "tiny_t.csv"
    tiny.write_text("d,x,y\n2025-01-01,1,0\n2025-01-02,2,1\n")
    a_tiny = cli.build_parser().parse_args(
        ["design", "--data", str(tiny), "--target", "y", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="at least 3 distinct"):
        plugins.get_plugin("tabular").prepare(a_tiny)
    a_badt = cli.build_parser().parse_args(
        ["design", "--data", str(tiny), "--target", "nope", "--time", "d", "--plugin", "tabular"]
    )
    with pytest.raises(CliError, match="not a column"):
        plugins.get_plugin("tabular").prepare(a_badt)


def test_close_final_branches_for_100_percent(tmp_path, monkeypatch):
    # base.py: /proc/meminfo without MemAvailable + next_command_for without optional extras
    orig_read_text = Path.read_text
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **kw: (
            "MemTotal: 1024 kB\n"
            if str(self) == "/proc/meminfo"
            else orig_read_text(self, *a, **kw)
        ),
    )
    assert base.available_ram_bytes() == base.DEFAULT_FALLBACK_RAM
    monkeypatch.setattr(Path, "read_text", orig_read_text)
    assert "--time" not in base.next_command_for("tabular", Path("a.csv"), {})
    assert "--gt" not in base.next_command_for("hsi", Path("a.npz"), {})

    # audio.py: decode error skipped & all-unreadable raises
    wd = tmp_path / "wav_fail"
    _write_wav(wd / "a" / "x.wav", np.zeros(200, dtype=np.float32), 8000, 2)
    _write_wav(wd / "b" / "y.wav", np.zeros(200, dtype=np.float32), 8000, 2)
    monkeypatch.setattr(audio, "_decode_pcm", lambda *a: (_ for _ in ()).throw(ValueError("boom")))
    with pytest.raises(CliError, match="no readable WAV"):
        audio.read(wd, {})

    # envi.py: multi-line braced header, OSError in _is_envi_hdr, .dat without .hdr
    meta_ml = envi.parse_header("ENVI\nwavelength = {\n  400,\n  500\n}\n")
    assert meta_ml["wavelength"] == [400.0, 500.0]
    lonely = tmp_path / "lonely.dat"
    lonely.write_bytes(b"\x00" * 16)
    assert envi.find_pair(lonely) is None
    fake_hdr = tmp_path / "e.hdr"
    fake_hdr.write_text("ENVI\n")
    orig_read_bytes = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: (
            (_ for _ in ()).throw(OSError("denied")) if self == fake_hdr else orig_read_bytes(self)
        ),
    )
    assert envi._is_envi_hdr(fake_hdr) is False
    assert hdf5.is_hdf5_file(fake_hdr) is False
    monkeypatch.setattr(Path, "read_bytes", orig_read_bytes)

    # geotiff.py: empty series, geotiff_metadata truthy, RAM error inside context
    if _deps.has("tifffile"):
        import tifffile

        t_ok = tmp_path / "g.tif"
        tifffile.imwrite(t_ok, np.zeros((3, 8, 8), dtype=np.float32))
        with pytest.raises(CliError, match="RAM"):
            geotiff.read(t_ok, {"max_bytes": 10})

        class _FakeTiff:
            def __init__(self, series, meta):
                self.series = series
                self.geotiff_metadata = meta

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        monkeypatch.setattr(tifffile, "TiffFile", lambda p: _FakeTiff([], None))
        with pytest.raises(CliError, match="no image pages"):
            geotiff.read(t_ok, {})

        class _FakeSeries:
            shape = (3, 8, 8)
            dtype = np.float32

            def asarray(self):
                return np.zeros((3, 8, 8), dtype=np.float32)

        monkeypatch.setattr(tifffile, "TiffFile", lambda p: _FakeTiff([_FakeSeries()], {"geo": 1}))
        rg = geotiff.read(t_ok, {})
        assert rg.extra_meta.get("geotiff") is True

    # hdf5.py: as_kind="hsi" without gt_key or gt
    if _deps.has("h5py"):
        import h5py

        hf = tmp_path / "one.h5"
        with h5py.File(hf, "w") as f:
            f.create_dataset("c", data=np.zeros((4, 4, 3), dtype=np.float32))
        assert hdf5.read(hf, {"as_kind": "hsi"}).kind == "hsi"

    # images.py: empty mask pair dir in sniff, header-none fallback, all corrupt, all masks corrupt, no csv, no matched rows
    ep = tmp_path / "ep"
    (ep / "images").mkdir(parents=True)
    (ep / "masks").mkdir(parents=True)
    assert images.sniff(ep) == []
    with pytest.raises(CliError, match="expected images and a CSV"):
        images.read(ep, {}, importer_name="image_csv")

    un = tmp_path / "un_hdr"
    _write_png_8bit(un / "a.png", np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(images, "image_header_shape", lambda _p: None)
    assert images.read(un, {}, importer_name="image_unlabelled").n_samples == 1
    (un / "bad1.png").write_bytes(b"xx")
    bad_only = tmp_path / "bad_only"
    bad_only.mkdir()
    (bad_only / "b.png").write_bytes(b"xx")
    with pytest.raises(CliError, match="no readable images"):
        images.read(bad_only, {}, importer_name="image_unlabelled")

    all_bad_m = tmp_path / "abm"
    _write_png_8bit(all_bad_m / "images" / "a.png", np.zeros((8, 8, 3), dtype=np.uint8))
    (all_bad_m / "masks").mkdir(parents=True)
    (all_bad_m / "masks" / "a.png").write_bytes(b"corrupt")
    with pytest.raises(CliError, match="no readable image\\+mask"):
        images.read(all_bad_m, {}, importer_name="image_masks")

    ic_empty = tmp_path / "ice"
    _write_png_8bit(ic_empty / "a.png", np.zeros((8, 8, 3), dtype=np.uint8))
    (ic_empty / "m.csv").write_text("file,y\na.png,\n")
    with pytest.raises(CliError, match="no rows matched"):
        images.read(ic_empty, {}, importer_name="image_csv")
    # Mixed object values where float() fails on second entry
    (ic_empty / "m.csv").write_text("file,y\na.png,1\na.png,two\n")
    # Also test string numeric target in non-string mixed list by passing directly via CSV with inf
    (ic_empty / "m.csv").write_text("file,y\na.png,inf\n")
    assert images.read(ic_empty, {}, importer_name="image_csv").classes == {"inf": 1}

    # nifti.py: 3D zoom, 4D with c=1 squeezed, 0 headers, get_fdata failure, NIfTI+CSV errors, <2 classes
    if _deps.has("nibabel"):
        import nibabel as nib

        n3 = tmp_path / "n3"
        for cls in ("a", "b"):
            (n3 / cls).mkdir(parents=True)
        nib.save(
            nib.Nifti1Image(np.ones((6, 6, 6), dtype=np.float32), np.eye(4)), n3 / "a" / "v1.nii"
        )
        nib.save(
            nib.Nifti1Image(np.ones((4, 4, 4, 1), dtype=np.float32), np.eye(4)), n3 / "b" / "v2.nii"
        )
        r3 = nifti.read(
            n3, {"size": "4x4x4", "resize_mode": "resize"}, importer_name="nifti_folders"
        )
        assert r3.arrays["vol"].shape == (2, 4, 4, 4)

        n_bad = tmp_path / "n_bad"
        (n_bad / "a").mkdir(parents=True)
        (n_bad / "b").mkdir(parents=True)
        (n_bad / "a" / "x.nii").write_bytes(b"bad")
        (n_bad / "b" / "y.nii").write_bytes(b"bad")
        with pytest.raises(CliError, match="no readable NIfTI headers|no readable NIfTI"):
            nifti.read(n_bad, {}, importer_name="nifti_folders")

        n_one = tmp_path / "n_one"
        (n_one / "only").mkdir(parents=True)
        nib.save(
            nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4)),
            n_one / "only" / "v.nii",
        )
        with pytest.raises(CliError, match="at least 2"):
            nifti.read(n_one, {}, importer_name="nifti_folders")

        nc = tmp_path / "nc_err"
        nc.mkdir()
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4), dtype=np.float32), np.eye(4)), nc / "v1.nii")
        (nc / "l.csv").write_text("file,label\nv1.nii,a\nv1.nii,\nmissing.nii,b\n")
        assert nifti.read(nc, {}, importer_name="nifti_csv").n_samples == 1
        with pytest.raises(CliError, match="not in"):
            nifti.read(nc, {"target": "nope"}, importer_name="nifti_csv")

        orig_load = nib.load

        class _FailData:
            def __init__(self, real):
                self.header = real.header

            def get_fdata(self, **kw):
                raise RuntimeError("corrupt payload")

        monkeypatch.setattr(nib, "load", lambda p: _FailData(orig_load(p)))
        with pytest.raises(CliError, match="no readable NIfTI"):
            nifti.read(n3, {}, importer_name="nifti_folders")
        monkeypatch.setattr(nib, "load", orig_load)

    # tables.py: all remaining branches
    assert tables.detect_date_columns(pd.DataFrame({"d": pd.to_datetime(["2025-01-01"] * 4)})) == []
    assert (
        tables.detect_date_columns(pd.DataFrame({"d": ["9999-99-99", "9999-98-99", "9999-97-99"]}))
        == []
    )
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("")
    assert tables.sniff(empty_csv) == []
    with pytest.raises(CliError, match="cannot read"):
        tables.read(empty_csv, {})
    one_col = tmp_path / "one.csv"
    one_col.write_text("only\na\nb\nc\n")
    assert tables.sniff(one_col) == []
    # Two text cols, 0 non-text cols
    two_txt = tmp_path / "two_txt.csv"
    two_txt.write_text(
        "t1,t2\n"
        + "\n".join(
            f'"hello world this is sentence {i}","another long text column value {i}"'
            for i in range(6)
        )
        + "\n"
    )
    assert tables.sniff(two_txt)
    # Date col + no numeric col
    date_only = tmp_path / "date_only.csv"
    date_only.write_text("d,cat\n2025-01-01,a\n2025-01-02,b\n2025-01-03,c\n")
    assert tables.sniff(date_only) == []
    with pytest.raises(CliError, match="no numeric value"):
        tables.read(date_only, {"as_kind": "forecasting"})
    # Date col + numeric col + no cat col
    date_num = tmp_path / "date_num.csv"
    date_num.write_text(
        "d,v\n"
        + "\n".join(f"2025-01-{i + 1:02d},{float(i)}" for i in range(15))
        + "\n2025-01-20,\n"
    )
    assert tables.sniff(date_num)
    r_dn = tables.read(date_num, {"as_kind": "forecasting"})
    assert r_dn.n_samples == 15 and any("missing values dropped" in why for _, why in r_dn.skipped)
    # Multi-series with 2 value columns and NO missing cells
    ms2 = tmp_path / "ms2.csv"
    rows_ms2 = ["d,s,v1,v2"]
    for i in range(12):
        for s in ("A", "B"):
            rows_ms2.append(f"2025-01-{i + 1:02d},{s},{i},{i * 2}")
    ms2.write_text("\n".join(rows_ms2) + "\n")
    r_ms2 = tables.read(
        ms2, {"as_kind": "forecasting", "time": "d", "series": "s", "target": "v1,v2"}
    )
    assert r_ms2.arrays["series"].shape == (12, 4)

    # Text CSV fallback non-numeric col, missing target, bad doc col, empty after drop, numeric target
    short_t = tmp_path / "short_t.csv"
    short_t.write_text("w,y\na,0\nb,1\nc,0\nd,1\n")
    rt_num = tables.read(short_t, {"as_kind": "text"})
    assert rt_num.classes == {"0": 2, "1": 2}
    with pytest.raises(CliError, match="--document-col"):
        tables.read(short_t, {"as_kind": "text", "document_col": "nope"})
    with pytest.raises(CliError, match="label column"):
        tables.read(one_col, {"as_kind": "text"})
    all_na = tmp_path / "all_na.csv"
    all_na.write_text("w,y\n,0\n,1\n")
    with pytest.raises(CliError, match="no rows"):
        tables.read(all_na, {"as_kind": "text", "text_col": "w"})

    # Tabular result: empty df, date warning, --time meta
    empty_df_csv = tmp_path / "hdr_only.csv"
    empty_df_csv.write_text("a,b\n")
    with pytest.raises(CliError, match="no rows"):
        tables.read(empty_df_csv, {"as_kind": "tabular"})
    r_tab_warn = tables.read(date_num, {"as_kind": "tabular"})
    assert r_tab_warn.warnings
    r_tab_t = tables.read(date_num, {"as_kind": "tabular", "time": "d", "target": "v"})
    assert r_tab_t.extra_meta["time_column"] == "d"

    if _deps.has("openpyxl"):
        import openpyxl

        # Excel nrows truncation + empty workbook (0 sheets)
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.append(["a", "b"])
        for i in range(5):
            ws.append([i, i])
        xl = tmp_path / "five.xlsx"
        wb.save(xl)
        _, df_trunc = tables.read_table_preview(xl, nrows=2)
        assert len(df_trunc) == 2

        class _EmptyWB:
            def __init__(self):
                self.sheetnames: list[str] = []

            def close(self):
                pass

        monkeypatch.setattr(openpyxl, "load_workbook", lambda *a, **kw: _EmptyWB())
        with pytest.raises(CliError, match="no sheets"):
            tables.read(xl, {})

    # importers/__init__.py remaining branches
    unknown = tmp_path / "x.weird"
    unknown.write_text("hi")
    with pytest.raises(CliError, match="cannot tell"):
        importers.import_data(unknown)
    # --as tabular on CSV, --as text --check
    assert importers.import_data(short_t, as_kind="tabular", check=True)[0].kind == "tabular"
    assert "--as text" in importers.import_data(short_t, as_kind="text", check=True)[0].next_command
    with pytest.raises(CliError, match="outside the workspace"):
        importers.import_data(
            short_t, as_kind="text", out=tmp_path.parent / "out.npz", workspace_root=tmp_path
        )
    # format_summary with classes=None, out=None, next=""
    min_res = base.ImportResult("tabular", "tabular_csv", "csv", 3, "3x2")
    assert "Samples: 3" in importers.format_summary(Path("x.csv"), min_res, None, None)

    # _needs_import & _is_large_source & resolve_data edge cases
    assert importers._needs_import(tmp_path / "nope.csv", "auto") == (False, None)
    v5_mat = tmp_path / "v5.mat"
    v5_mat.write_bytes(b"MATLAB 5.0 MAT-file")
    assert importers._needs_import(v5_mat, "auto") == (False, None)
    v73_mat = tmp_path / "v73.mat"
    v73_mat.write_bytes(hdf5.HDF5_MAGIC + b"\x00" * 16)
    assert importers._needs_import(v73_mat, "auto") == (True, None)
    # Auto text CSV detection in _needs_import
    auto_txt = tmp_path / "auto_txt.csv"
    auto_txt.write_text(
        "text,label\n"
        + "\n".join(
            f'"a very nice long review sentence number {i}",{"pos" if i % 2 == 0 else "neg"}'
            for i in range(10)
        )
        + "\n"
    )
    assert importers._needs_import(auto_txt, "auto") == (True, "text")
    assert tables.read(auto_txt, {"as_kind": "text"}).kind == "text"
    npz_f = tmp_path / "already.npz"
    np.savez(npz_f, X=np.zeros((2, 2)))
    assert importers._needs_import(npz_f, "auto") == (False, None)
    with pytest.raises(CliError, match="cannot import"):
        importers.import_data(un, as_kind="volume")
    assert importers._is_large_source(auto_txt, None) is False
    # Large folder by bytes (few files, huge threshold mocked)
    monkeypatch.setattr(importers, "SYNC_MAX_BYTES", 5)
    assert importers._is_large_source(auto_txt, None) is True
    small_dir = tmp_path / "small_d"
    small_dir.mkdir()
    (small_dir / "f.txt").write_text("0123456789")
    assert importers._is_large_source(small_dir, None) is True
    monkeypatch.setattr(importers, "SYNC_MAX_BYTES", 25 * 1024 * 1024)

    # resolve_data with target, corrupt origin.json rebuilds cleanly + cache hit without log_fn + native passthrough
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws_cov"))
    r1 = importers.resolve_data(auto_txt, plugin="text", target="label")
    assert r1.imported and not r1.reused and r1.origin is not None
    r2 = importers.resolve_data(auto_txt, plugin="text", target="label")
    assert r2.imported and r2.reused
    r1.origin.write_text("{corrupt json")
    r3 = importers.resolve_data(auto_txt, plugin="text", target="label", log_fn=lambda _m: None)
    assert r3.imported and not r3.reused
    assert importers.resolve_data(short_t, plugin="tabular").imported is False

    # TabularPlugin date-column warning with no categorical column (date, x0, sales)
    num_date = tmp_path / "num_date.csv"
    num_date.write_text(
        "date,x0,sales\n"
        + "\n".join(
            f"2025-{(i // 28) + 1:02d}-{(i % 28) + 1:02d},{i},{10.0 + i}" for i in range(40)
        )
        + "\n"
    )
    a_nd = cli.build_parser().parse_args(
        ["design", "--data", str(num_date), "--target", "sales", "--plugin", "tabular"]
    )
    d_nd = plugins.get_plugin("tabular").prepare(a_nd)
    assert any("--time date" in w and "--series" not in w for w in d_nd["warnings"])

    # resolve_args native passthrough + explicit plugin import + sniff_for_start native & unsupported
    ns_nat = argparse.Namespace(data=str(short_t), plugin="tabular", target="y", time="w")
    assert importers.resolve_args(ns_nat).imported is False
    ns_exp = argparse.Namespace(data=str(auto_txt), plugin="text", target="label")
    assert importers.resolve_args(ns_exp).imported is True and ns_exp.plugin == "text"
    assert importers.sniff_for_start(short_t) is None
    one_png = _write_png_8bit(tmp_path / "single_s.png", np.zeros((4, 4, 3), dtype=np.uint8))
    with pytest.raises(CliError, match="single image"):
        importers.sniff_for_start(one_png)
