"""Pictures and cubes as they are for `--plugin image_restoration` (dlnet/importers/pictures.py):
never resampled, only cut; real pairs from two folders; one picture; every cube format."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from dlnet import cli, import_cli, importers, plugins
from dlnet.cli_util import CliError
from dlnet.importers import _deps, pictures

Image = pytest.importorskip("PIL.Image")


@pytest.fixture(autouse=True)
def _own_cache(monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.chdir(tmp_path)


def pic(h=48, w=40, k=0, channels=3):
    y, x = np.mgrid[:h, :w]
    a = 128 + 80 * np.sin((x + 3 * k) / 5 + k) + 40 * np.cos(y / 7)
    a = np.stack([a, a * 0.8, 255 - a, a * 0 + 200][:channels], -1)
    return np.clip(a, 0, 255).astype(np.uint8)


def folder(path: Path, sizes, ext="png", **kw) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    for k, (h, w) in enumerate(sizes):
        Image.fromarray(pic(h, w, k, **kw)).save(path / f"p{k:02d}.{ext}")
    return path


def read(path, **options):
    return importers.import_data(path, as_kind="image_restoration", check=True, options=options)[0]


def png16(path: Path, a: np.ndarray, ctype: int) -> None:
    """A 16-bit PNG with row filter 0: Pillow writes only grey ones."""
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    rows = b"".join(b"\0" + row.astype(">u2").tobytes() for row in a)
    head = struct.pack(">IIBBBBB", a.shape[1], a.shape[0], 16, ctype, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + chunk(b"IDAT", zlib.compress(rows))
                     + chunk(b"IEND", b""))  # fmt: skip


# ---------------------------------------------------------------- a folder of pictures


def test_pictures_of_one_size_are_taken_pixel_by_pixel(tmp_path):
    r = read(folder(tmp_path / "photos", [(48, 40)] * 6))
    assert r.kind == "image_restoration" and r.arrays["X"].dtype == np.uint8
    assert np.array_equal(r.arrays["X"], np.stack([pic(k=k) for k in range(6)]))
    assert "photo" not in r.arrays and not r.warnings


def test_pictures_of_different_sizes_are_cut_and_never_resampled(tmp_path):
    sizes = [(48, 40), (60, 40), (48, 100), (100, 90), (48, 41)]
    r = read(folder(tmp_path / "photos", sizes))
    X, photo = r.arrays["X"], r.arrays["photo"]
    assert X.shape[1:] == (48, 40, 3)
    assert np.bincount(photo).tolist() == [1, 1, 2, 4, 1]  # the pieces of one picture are named
    for piece, k in zip(X, photo, strict=True):  # every piece is a window of its picture
        whole = pic(*sizes[k], k)
        found = [
            (r0, c0)
            for r0 in range(sizes[k][0] - 47)
            for c0 in range(sizes[k][1] - 39)
            if np.array_equal(whole[r0 : r0 + 48, c0 : c0 + 40], piece)
        ]
        assert found
    share = 9 * 48 * 40 / sum(h * w for h, w in sizes)
    note = next(w for w in r.warnings if "cut" in w)
    assert f"{100 * share:.0f} %" in note and "48 x 40" in note and "nothing is resampled" in note


def test_few_pictures_of_different_sizes_give_their_middle(tmp_path):
    """Fewer than five pictures are split by regions, which needs one array per picture."""
    r = read(folder(tmp_path / "photos", [(48, 40), (60, 50)]))
    assert r.arrays["X"].shape == (2, 48, 40, 3) and "photo" not in r.arrays
    assert np.array_equal(r.arrays["X"][1], pic(60, 50, 1)[6:54, 5:45])


def test_a_thumbnail_does_not_set_the_size_of_all_pictures(tmp_path):
    r = read(folder(tmp_path / "photos", [(48, 40)] * 5 + [(10, 10)]))
    assert r.arrays["X"].shape == (5, 48, 40, 3)
    assert any("p05.png" in name and "smaller" in why for name, why in r.skipped)


def test_size_is_a_cut_too(tmp_path):
    r = read(folder(tmp_path / "photos", [(48, 40)] * 6), size="16x20")
    assert r.arrays["X"].shape == (6, 16, 20, 3)
    assert np.array_equal(r.arrays["X"][0], pic()[16:32, 10:30])
    with pytest.raises(CliError, match="no picture is as large as"):
        read(tmp_path / "photos", size="500x500")


def test_large_pictures_give_their_middle_so_that_all_fit_into_memory(tmp_path, monkeypatch):
    monkeypatch.setattr(pictures, "MAX_VALUES", 6 * 24 * 24 * 3)
    monkeypatch.setattr(pictures, "MIN_SIDE", 8)
    r = read(folder(tmp_path / "photos", [(48, 48)] * 6))
    assert r.arrays["X"].shape == (6, 24, 24, 3)
    assert any("memory" in w and "25 %" in w and "--size" in w for w in r.warnings)
    monkeypatch.setattr(pictures, "MIN_SIDE", 40)  # then fewer pictures, spread over all of them
    monkeypatch.setattr(pictures, "MAX_VALUES", 2 * 40 * 40 * 3)
    r = read(tmp_path / "photos")
    assert r.arrays["X"].shape == (2, 40, 40, 3) and "2 of 6 pictures" in r.warnings[0]


def test_grey_colour_and_alpha(tmp_path):
    d = folder(tmp_path / "photos", [(48, 40)] * 5)
    Image.fromarray(pic(k=9, channels=4)).save(d / "x_alpha.png")
    Image.fromarray(pic(k=8)[..., 0]).save(d / "y_grey.png")
    Image.fromarray(pic(k=7)).convert("P").save(d / "z_palette.png")
    Image.fromarray(pic(k=6)).convert("LA").save(d / "z_la.png")
    r = read(d)
    X = r.arrays["X"]
    assert X.shape == (9, 48, 40, 3)
    assert np.array_equal(X[5], pic(k=9))  # the transparency is left out, the colours stay
    assert np.array_equal(X[6], np.repeat(pic(k=8)[..., :1], 3, 2))
    assert (
        np.abs(X[8].astype(int) - pic(k=7)).mean() < 20
    )  # colours of the palette, not its numbers
    assert "2 picture" in r.choices["alpha"] and "grey" in r.choices["channels"]


def test_grey_pictures_stay_grey(tmp_path):
    d = tmp_path / "grey"
    d.mkdir()
    for k in range(5):
        Image.fromarray(pic(k=k)[..., 0]).save(d / f"{k}.png")
    assert read(d).arrays["X"].shape == (5, 48, 40, 1)


def test_sixteen_bit_pictures_keep_their_values(tmp_path):
    d = tmp_path / "deep"
    d.mkdir()
    a = np.random.default_rng(0).integers(0, 65536, (5, 20, 24, 3), dtype=np.uint16)
    for k in range(5):
        png16(d / f"{k}.png", a[k], 2)
    r = read(d)
    assert r.arrays["X"].dtype == np.uint16 and np.array_equal(r.arrays["X"], a)
    Image.fromarray(a[0, ..., 0]).save(d / "5.png")  # grey, read by Pillow or without it
    Image.fromarray(np.full((20, 24, 3), 255, np.uint8)).save(d / "6.png")
    r = read(d)
    assert (
        np.array_equal(r.arrays["X"][5, ..., 1], a[0, ..., 0]) and (r.arrays["X"][6] == 65535).all()
    )
    assert "8-bit" in r.choices["depth"]


def test_jpeg_files_get_one_honest_sentence(tmp_path):
    d = folder(tmp_path / "photos", [(48, 40)] * 4, ext="jpg")
    folder(d, [(48, 40)] * 2)
    notes = [w for w in read(d).warnings if "JPEG" in w]
    assert len(notes) == 1 and "4 of 6" in notes[0] and "artefacts" in notes[0]


def test_a_broken_picture_is_named_and_no_picture_at_all_is_refused(tmp_path):
    d = folder(tmp_path / "photos", [(48, 40)] * 5)
    (d / "p03.png").write_bytes(b"not a picture")
    (d / "p04.jpg").write_bytes((d / "p04.png").read_bytes()[:300])
    (d / "p04.png").unlink()
    r = read(d)
    assert len(r.arrays["X"]) == 3 and {n for n, _ in r.skipped} == {"p03.png", "p04.jpg"}
    for f in d.iterdir():
        f.write_bytes(b"no")
    with pytest.raises(CliError, match="no readable picture"):
        read(d)


def test_class_folders_and_image_folders_lend_their_pictures(tmp_path):
    for c in ("cat", "dog"):
        folder(tmp_path / "classes" / c, [(24, 24)] * 3)
    r = read(tmp_path / "classes")
    assert len(r.arrays["X"]) == 6 and any("names of the folders" in w for w in r.warnings)
    folder(tmp_path / "seg" / "images", [(24, 24)] * 5)
    folder(tmp_path / "seg" / "masks", [(24, 24)] * 5)
    assert len(read(tmp_path / "seg").arrays["X"]) == 5  # a mask is no photo


def test_tiff_pictures_of_a_folder(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    d = tmp_path / "t"
    d.mkdir()
    a = np.random.default_rng(0).integers(0, 65536, (5, 20, 24, 3), dtype=np.uint16)
    for k in range(5):
        tifffile.imwrite(d / f"{k}.tif", a[k] if k else np.moveaxis(a[k], 2, 0))
    assert np.array_equal(read(d).arrays["X"], a)
    grey = tmp_path / "grey.tif"
    tifffile.imwrite(grey, a[0, ..., 0])
    assert np.array_equal(pictures.read_picture(grey, {}, pictures.Counter()), a[0, ..., :1])
    tifffile.imwrite(d / "5.tif", np.zeros((2, 3, 20, 24), np.uint16))
    assert "4 axes" in dict(read(d).skipped)["5.tif"]


def test_float_pictures_cannot_be_mixed_with_whole_numbers(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    d = folder(tmp_path / "t", [(20, 24)] * 5)
    tifffile.imwrite(d / "f.tif", np.zeros((20, 24, 3), np.float32))
    with pytest.raises(CliError, match=r"f\.tif.*real numbers"):
        read(d)


def test_without_pillow_png_files_are_still_read(tmp_path, monkeypatch):
    d = folder(tmp_path / "photos", [(12, 10)] * 5)
    folder(d, [(12, 10)], ext="jpg")
    has = _deps.has
    monkeypatch.setitem(sys.modules, "PIL.Image", None)
    monkeypatch.setattr(_deps, "has", lambda name: name != "PIL" and has(name))
    with pytest.raises(CliError, match="Pillow"):
        read(d)
    (d / "p00.jpg").unlink()
    assert np.array_equal(read(d).arrays["X"][2], pic(12, 10, 2))


def test_a_turned_photo_is_read_as_viewers_show_it(tmp_path):
    d = folder(tmp_path / "photos", [(40, 48)] * 4)
    exif = Image.Exif()
    exif[274] = 6  # the camera was turned
    Image.fromarray(pic(48, 40, 7)).save(d / "turned.jpg", exif=exif, quality=100, subsampling=0)
    r = read(d)
    assert r.arrays["X"].shape == (5, 40, 48, 3) and "photo" not in r.arrays
    assert "1 image" in r.choices["exif_orientation"]
    shown = np.rot90(pic(48, 40, 7), -1).astype(int)
    assert np.abs(r.arrays["X"][4].astype(int) - shown).mean() < 3


def test_black_and_white_and_whole_number_files(tmp_path, monkeypatch):
    d = tmp_path / "scans"
    d.mkdir()
    for k in range(5):
        Image.fromarray(pic(k=k, channels=1)[..., 0] > 128).save(d / f"{k}.png")
    assert set(np.unique(read(d).arrays["X"])) == {0, 255}
    has = _deps.has  # without tifffile Pillow reads the file, and gives 32-bit whole numbers
    monkeypatch.setattr(_deps, "has", lambda name: name != "tifffile" and has(name))
    whole = np.arange(48 * 40, dtype=np.int32).reshape(48, 40) * 30
    f = tmp_path / "whole.tif"
    Image.fromarray(whole).save(f)
    a = pictures.read_picture(f, {}, pictures.Counter())
    assert a.dtype == np.uint16 and np.array_equal(a[..., 0], whole)


def test_cubes_and_pictures_in_one_folder_are_refused(tmp_path):
    tifffile = pytest.importorskip("tifffile")
    d = folder(tmp_path / "t", [(20, 24)] * 5)
    tifffile.imwrite(d / "many.tif", np.zeros((20, 24, 6), np.uint8), photometric="minisblack")
    with pytest.raises(CliError, match=r"many\.tif: 6"):
        read(d)


def test_a_picture_cut_off_in_its_pixels_is_left_out(tmp_path):
    d = folder(tmp_path / "photos", [(48, 40)] * 6)
    whole = (d / "p00.png").read_bytes()
    (d / "p00.png").write_bytes(whole[:200])  # its header is fine
    r = read(d)
    assert len(r.arrays["X"]) == 5 and dict(r.skipped)["p00.png"].startswith("unreadable")
    for f in d.iterdir():
        f.write_bytes(f.read_bytes()[:200])
    with pytest.raises(CliError, match="no readable picture"):
        read(d)


def test_a_package_reads_sixteen_bit_grey_pictures(tmp_path):
    from dlnet import restoration_data as R

    a = np.arange(48 * 40, dtype=np.uint16).reshape(48, 40) * 30
    png16(tmp_path / "g.png", a[..., None], 0)
    pre = {"scale": 1, "lo": 0.0, "hi": 57570.0, "bands": 1}
    assert np.array_equal(R.read_input(tmp_path / "g.png", {}, pre)[0][0, ..., 0], a)
    x, _ = R.read_input(tmp_path / "g.png", {}, {**pre, "hi": 255.0, "bands": 3})
    assert x.shape == (1, 48, 40, 3) and np.allclose(x[0, ..., 2], a / 65535 * 255, atol=1e-3)


# ---------------------------------------------------------------- one picture, cubes


def test_one_picture_is_split_by_regions_like_one_scene(tmp_path):
    folder(tmp_path / "one", [(160, 200)])
    r = read(tmp_path / "one" / "p00.png")
    assert r.arrays["X"].shape == (1, 160, 200, 3) and r.n_samples == 1
    args = cli.build_parser().parse_args(
        ["plan", "--data", "one/p00.png", "--plugin", "image_restoration", "--task", "denoising"]
    )
    importers.resolve_args(args)
    d = plugins.get_plugin("image_restoration").prepare(args)
    assert d["info"]["split_by"] == "region" and d["in_dim"] == 3


def test_one_picture_without_a_plugin_is_refused_with_the_command_that_works(tmp_path):
    folder(tmp_path / "one", [(160, 200)])
    with pytest.raises(CliError) as e:
        importers.resolve_data(tmp_path / "one" / "p00.png")
    assert "--plugin image_restoration --task denoising" in e.value.message


def cube_file(tmp_path: Path, kind: str) -> Path:
    cube = np.random.default_rng(0).integers(1, 900, (128, 136, 6)).astype(np.uint16)
    cube[0, 0] = 900
    p = tmp_path / f"cube.{kind}"
    if kind == "tif":
        pytest.importorskip("tifffile").imwrite(p, np.moveaxis(cube, 2, 0))
    elif kind == "dat":
        cube.astype("<u2").tofile(p)
        p.with_suffix(".hdr").write_text(
            "ENVI\nsamples = 136\nlines = 128\nbands = 6\nheader offset = 0\ndata type = 12\n"
            "interleave = bip\nbyte order = 0\ndata ignore value = 900\n"
        )
    else:
        h5py = pytest.importorskip("h5py")
        with h5py.File(p, "w") as f:
            f["cube"] = cube.T if kind == "mat" else cube
    return p


@pytest.mark.parametrize("kind", ["tif", "dat", "h5", "he5", "mat"])
def test_every_cube_format_is_read_for_restoration(tmp_path, kind):
    from dlnet import restoration_data

    p = cube_file(tmp_path, kind)
    res = importers.resolve_data(p, plugin="image_restoration")
    clean, degraded, groups = restoration_data.read(res.path, {})
    assert clean.shape == (1, 128, 136, 6) and degraded is None and groups is None
    assert np.isnan(clean).any() == (kind == "dat")  # an ignored value is no zero
    d = restoration_data.build(clean, task="denoising")
    assert d["info"]["split_by"] == "region"


def test_a_picture_in_a_cube_format(tmp_path):
    """One RGB or grey picture as TIFF, a grey one in HDF5, and a stack of pictures."""
    tifffile, h5py = pytest.importorskip("tifffile"), pytest.importorskip("h5py")
    tifffile.imwrite(tmp_path / "rgb.tif", pic(64, 70))
    r = read(tmp_path / "rgb.tif")
    assert r.arrays["X"].shape == (1, 64, 70, 3) and r.arrays["X"].dtype == np.uint8
    assert not r.warnings
    tifffile.imwrite(tmp_path / "grey.tif", pic(64, 70)[..., 0])
    assert read(tmp_path / "grey.tif").arrays["X"].shape == (1, 64, 70, 1)
    with h5py.File(tmp_path / "g.h5", "w") as f:
        f["a"] = pic(64, 70)[..., 0]
    assert read(tmp_path / "g.h5").arrays["X"].shape == (1, 64, 70, 1)
    with h5py.File(tmp_path / "s.h5", "w") as f:
        f["a"] = np.stack([pic(k=k) for k in range(5)])
    r = read(tmp_path / "s.h5")
    assert r.arrays["X"].shape == (5, 48, 40, 3) and r.n_samples == 5
    tifffile.imwrite(tmp_path / "s.tif", np.stack([pic(k=k) for k in range(5)]))
    assert read(tmp_path / "s.tif").arrays["X"].shape == (5, 48, 40, 3)


def test_the_array_named_for_the_import_is_not_asked_of_the_imported_file(tmp_path):
    h5py = pytest.importorskip("h5py")
    with h5py.File(tmp_path / "two.h5", "w") as f:
        f["a"], f["b"] = np.ones((70, 80, 6)), np.random.default_rng(0).random((70, 80, 6))
    args = cli.build_parser().parse_args(
        ["design", "--data", "two.h5", "--plugin", "image_restoration", "--task", "denoising", "--cube-key", "b"]
    )  # fmt: skip
    importers.resolve_args(args)
    assert args.cube_key is None and np.load(args.data)["X"].std() > 0


# ---------------------------------------------------------------- real pairs


def pairs(root: Path, bad="noisy", good="clean", n=6, size=(48, 40), lost=()) -> Path:
    g = np.random.default_rng(0)
    for d in (bad, good):
        (root / d).mkdir(parents=True, exist_ok=True)
    for k in range(n):
        a = pic(*size, k)
        Image.fromarray(a).save(root / good / f"{k}.png")
        if k not in lost:
            b = np.clip(a + g.normal(0, 20, a.shape), 0, 255).astype(np.uint8)
            Image.fromarray(b).save(root / bad / f"{k}.png")
    return root


@pytest.mark.parametrize("names", [("noisy", "clean"), ("input", "target"), ("blur", "sharp"), ("LQ", "GT"),
                                   ("low", "high"), ("Blurry", "Sharp")])  # fmt: skip
def test_two_folders_with_the_same_names_are_real_pairs_without_a_plugin(tmp_path, names):
    res = importers.resolve_data(pairs(tmp_path / "p", *names))
    assert res.plugin == "image_restoration"
    z = np.load(res.path)
    assert np.array_equal(z["clean"], np.stack([pic(k=k) for k in range(6)]))
    assert 0 < np.abs(z["noisy"].astype(int) - z["clean"]).mean() < 25


def test_a_missing_partner_is_named(tmp_path):
    r = read(pairs(tmp_path / "p", lost=(2,)))
    assert len(r.arrays["clean"]) == 5 and len(r.arrays["noisy"]) == 5
    assert any("clean/2.png" in w and "noisy" in w for w in r.warnings)
    assert ("clean/2.png", "no picture of this name in noisy/") in r.skipped
    (tmp_path / "p" / "noisy" / "x.png").write_bytes((tmp_path / "p/noisy/1.png").read_bytes())
    assert ("noisy/x.png", "no picture of this name in clean/") in read(tmp_path / "p").skipped


def test_pairs_without_any_common_name_are_refused(tmp_path):
    pairs(tmp_path / "p", lost=range(6))
    folder(tmp_path / "p" / "noisy", [(48, 40)] * 3)
    with pytest.raises(CliError, match="same file name"):
        read(tmp_path / "p")


def test_pairs_of_different_sizes_are_cut_at_the_same_place(tmp_path):
    root = pairs(tmp_path / "p", n=5)
    a = pic(100, 90, 7)
    for d in ("noisy", "clean"):
        Image.fromarray(a).save(root / d / "7.png")
    r = read(root)
    assert np.array_equal(r.arrays["photo"], [0, 1, 2, 3, 4, 5, 5, 5, 5])
    assert np.array_equal(r.arrays["noisy"][5:], r.arrays["clean"][5:])


def test_a_pair_of_two_sizes_is_no_pair(tmp_path):
    root = pairs(tmp_path / "p", "lq", "gt")
    for f in (root / "lq").iterdir():
        Image.open(f).resize((20, 24)).save(f)
    with pytest.raises(CliError, match="super_resolution") as e:
        importers.resolve_data(root)
    assert "lq/0.png is 24 x 20" in e.value.message and str(root / "gt") in e.value.message


def test_low_and_high_are_classes_when_the_pictures_do_not_show_the_same(tmp_path):
    root = tmp_path / "risk"
    g = np.random.default_rng(0)
    for d in ("low", "high"):
        (root / d).mkdir(parents=True)
        for k in range(6):
            Image.fromarray(g.integers(0, 255, (24, 24, 3), np.uint8)).save(root / d / f"{k}.png")
    assert importers.resolve_data(root).plugin == "image_classification"


def test_low_and_high_are_classes_next_to_a_third_folder_or_with_other_names(tmp_path):
    root = pairs(tmp_path / "a", "low", "high")
    folder(root / "medium", [(48, 40)] * 6)
    assert importers.sniff_all(root)[0].kind == "image_classification"
    root = pairs(tmp_path / "b", "low", "high", lost=(1,))
    assert importers.sniff_all(root)[0].kind == "image_classification"
    root = pairs(tmp_path / "c", "low", "high")
    (root / "low" / "0.png").write_bytes(b"broken")
    assert importers.sniff_all(root)[0].kind == "image_classification"


# ---------------------------------------------------------------- import, plan, MCP, errors


def test_import_command_writes_the_file_its_origin_and_the_next_command(tmp_path, capsys):
    folder(tmp_path / "photos", [(48, 40), (60, 50)] * 3)
    args = cli.build_parser().parse_args(
        ["import", "photos", "--as", "image_restoration", "--out", "p.npz"]
    )
    assert import_cli.run(args) == 0
    out = capsys.readouterr().out
    assert "--plugin image_restoration --task denoising" in out and "nothing is resampled" in out
    origin = json.loads(Path("p.npz.origin.json").read_text(encoding="utf-8"))
    assert origin["kind"] == "image_restoration" and len(origin["sources"]) == 6
    pairs(tmp_path / "q")
    args = cli.build_parser().parse_args(["import", "q", "--out", "q.npz"])
    assert import_cli.run(args) == 0
    assert "--task" not in capsys.readouterr().out.split("Next:")[1]  # real pairs need none


def test_what_was_cut_is_in_the_warnings_of_the_leaderboard(tmp_path):
    folder(tmp_path / "photos", [(48, 40), (60, 50), (100, 90)] * 2, ext="jpg")
    args = cli.build_parser().parse_args(
        ["design", "--data", "photos", "--plugin", "denoising", "--task", "denoising"]
    )
    importers.resolve_args(args)
    d = plugins.get_plugin("image_restoration").prepare(args)
    text = " ".join(d["warnings"])
    assert "nothing is resampled" in text and "JPEG" in text
    assert (
        d["keys"]["group_key"] == "photo" and d["info"]["groups"]
    )  # pieces of a photo stay together


def test_mcp_profile_reads_a_folder_for_the_plugin_it_was_given(tmp_path):
    from dlnet.mcp_tools import Service

    tools = Service(tmp_path / "ws")
    folder(tools.ws.root / "data" / "photos", [(48, 40), (60, 50)] * 3)
    p, data, _, _ = tools._prepare(
        {"data": "data/photos", "plugin": "image_restoration", "task": "denoising"}
    )
    assert p.name == "image_restoration" and data["ytr"].shape[2] == 32
    assert "nothing is resampled" in " ".join(data["warnings"])


def test_a_plugin_that_cannot_read_the_data_names_those_that_can(tmp_path):
    folder(tmp_path / "photos", [(48, 40)] * 5)
    with pytest.raises(CliError) as e:
        importers.resolve_data("photos", plugin="audio")
    m = e.value.message
    assert "5 unlabelled images" in m and "WAV" not in m
    assert (
        "--plugin image_reconstruction" in m and "--plugin image_restoration --task denoising" in m
    )
    with pytest.raises(CliError) as e:  # a plugin that reads no raw data at all
        importers.resolve_data("photos", plugin="anomaly")
    assert ".npz" in e.value.message and "--plugin image_restoration" in e.value.message
    (tmp_path / "coco.json").write_text('{"images": [], "annotations": [], "categories": []}')
    with pytest.raises(CliError, match="COCO"):  # nothing reads it: the reason of its reader
        importers.resolve_data("coco.json", plugin="audio")
    (tmp_path / "empty").mkdir()
    with pytest.raises(CliError, match="cannot tell the data type"):
        importers.resolve_data("empty", plugin="audio")


# ---------------------------------------------------------------- end to end


@pytest.mark.e2e
def test_from_a_folder_of_photos_to_a_restored_photo(tmp_path):
    """design -> the package trains on the imported file, restores one PNG and passes its own tests."""
    folder(tmp_path / "photos", [(48, 40), (60, 50)] * 5)
    assert cli.main(["design", "--data", "photos", "--plugin", "image_restoration", "--task", "denoising",
                     "--budget", "12ep", "--topk", "1", "--zoo", "0", "--per-family", "1", "--evolve", "0",
                     "--out", "run"]) == 0  # fmt: skip
    board = json.loads(Path("run/leaderboard.json").read_text(encoding="utf-8"))
    pkg = next(Path("run").glob("top1_*"))
    data = board.get("data_path")
    data = data or next((tmp_path / "cache" / "imported").glob("*.npz"))
    run = lambda *a: subprocess.run([sys.executable, *map(str, a)], cwd=pkg, capture_output=True, text=True, check=False)  # fmt: skip
    r = run("train.py", "--data", data, "--epochs", "1")
    assert r.returncode == 0, r.stderr
    r = run("predict.py", "--data", tmp_path / "photos" / "p01.png", "--out", tmp_path / "out.png")
    assert r.returncode == 0, r.stderr
    assert Image.open(tmp_path / "out.png").size == (50, 60)
    r = run("-m", "pytest", "-q")
    assert r.returncode == 0, r.stdout
