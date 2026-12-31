"""dlnet/picture.py: a cube, an error map and a class map as PNG pictures for the dashboard."""

import base64

import numpy as np
import pytest

from dlnet import picture


def _read(data: bytes, tmp_path) -> np.ndarray:
    """The pixels as an independent reader sees them."""
    pil = pytest.importorskip("PIL.Image")
    path = tmp_path / "x.png"
    path.write_bytes(data)
    return np.asarray(pil.open(path))


def test_a_png_holds_exactly_the_given_pixels(tmp_path):
    rgb = np.random.default_rng(0).integers(0, 256, (5, 7, 3)).astype(np.uint8)
    assert (_read(picture.png(rgb), tmp_path) == rgb).all()
    uri = picture.data_uri(rgb)
    assert base64.b64decode(uri.removeprefix("data:image/png;base64,")) == picture.png(rgb)


@pytest.mark.parametrize("bad", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)])
def test_only_eight_bit_rgb_becomes_a_png(bad):
    with pytest.raises(ValueError, match="uint8"):
        picture.png(bad)


def test_the_bands_are_red_green_and_blue_when_the_wavelengths_are_known():
    nm = np.linspace(400, 2500, 211)  # every 10 nm
    r, g, b = picture.rgb_bands(211, nm)
    assert (nm[r], nm[g], nm[b]) == (660, 550, 450)
    assert picture.rgb_bands(211, nm / 1000) == (r, g, b)  # micrometres


def test_the_bands_without_wavelengths_run_from_long_to_short():
    r, g, b = picture.rgb_bands(103)
    assert 0 <= b < g < r < 103
    assert picture.rgb_bands(3) == (0, 1, 2)  # an ordinary picture is already red, green, blue
    assert picture.rgb_bands(1) == (0, 0, 0)
    assert len(set(picture.rgb_bands(2))) <= 2


def test_two_pictures_with_the_limits_of_the_first_can_be_compared():
    cube = np.random.default_rng(1).normal(size=(20, 30, 8))
    look = picture.Look.of(cube)
    truth, darker = look.draw(cube), look.draw(cube - 0.5)
    assert truth.dtype == np.uint8 and truth.shape == (20, 30, 3)
    assert (darker.astype(int) <= truth.astype(int)).all() and darker.mean() < truth.mean()
    lo, hi = np.percentile(cube[:, :, look.bands[0]], (2, 98))
    assert look.low[0] == pytest.approx(lo) and look.high[0] == pytest.approx(hi)


def test_missing_values_are_black_and_do_not_set_the_limits():
    cube = np.ones((10, 10, 3)) * np.arange(10)[:, None, None]
    holes = cube.copy()
    holes[0, 0] = np.nan
    holes[0, 1] = np.inf
    out = picture.Look.of(holes).draw(holes)
    assert (out[0, 0] == 0).all() and (out[0, 1] == 0).all() and out.max() == 255
    empty = np.full((4, 4, 3), np.nan)
    assert (picture.Look.of(empty).draw(empty) == 0).all()
    flat = np.ones((4, 4, 3))
    assert (picture.Look.of(flat).draw(flat) == 0).all()  # one value: no contrast to show


def test_an_error_map_runs_from_white_to_dark_and_stops_at_the_top():
    out = picture.heat(np.array([[0.0, 0.5, 1.0, 9.0, np.nan]]), 1.0)
    assert out[0, 0].tolist() == [255, 255, 255]
    assert out[0, 2].tolist() == out[0, 3].tolist() == list(picture.HEAT[-1])
    light = out[0].astype(int).sum(axis=1)
    assert light[0] > light[1] > light[2]
    assert out[0, 4].tolist() == list(picture.NOTHING)
    assert (picture.heat(np.zeros((2, 2)), 0.0) == 255).all()  # no error anywhere


def test_classes_keep_their_colour_and_unlabelled_pixels_are_neutral():
    gt = np.array([[0, 1, 2], [16, 17, 40]])
    out = picture.classes(gt)
    assert out[0, 0].tolist() == list(picture.NOTHING)
    assert out[0, 1].tolist() == list(picture.class_colour(1))
    assert (picture.classes(gt[:1])[0] == out[0]).all()  # the colour does not depend on the others
    colours = [picture.class_colour(i) for i in range(1, 41)]
    assert len(set(colours)) == 40 and picture.NOTHING not in colours


def test_a_large_picture_is_thinned_and_says_by_how_much():
    img = np.arange(1000 * 40).reshape(1000, 40)
    small, step = picture.thin(img, 250)
    assert small.shape == (250, 10) and step == 4 and (small == img[::4, ::4]).all()
    same, one = picture.thin(img, 1000)
    assert same is img and one == 1
