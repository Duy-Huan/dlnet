"""Pictures for the dashboard and for papers, drawn with numpy alone: a cube in true colour, an error
map, a map of classes, and the PNG that holds them.

Two pictures can only be compared when they share their contrast: `Look.of(truth)` fixes the bands and the
limits once and draws every method with them; `heat(error, top)` takes one top for all methods.
"""

from __future__ import annotations

import base64
import colorsys
import struct
import zlib
from dataclasses import dataclass

import numpy as np

RGB_NM = (660.0, 550.0, 450.0)  # red, green, blue: the targets of `toolbox.hsi.colorize`
RGB_SHARE = (0.65, 0.45, 0.2)  # without wavelengths: where they lie in the range of most sensors
STRETCH = (2.0, 98.0)  # percentiles that become black and white
NOTHING = (225, 228, 232)  # a pixel without a value: no label, no measurement
# ColorBrewer OrRd, from no error to the largest one: its lightness falls all the way, so it also reads in grey
HEAT = ((255, 255, 255), (253, 212, 158), (252, 141, 89), (215, 48, 31), (127, 0, 0))


def png(rgb: np.ndarray) -> bytes:
    """(rows, cols, 3) uint8 as a PNG file: 8 bits per channel, no filter."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"a picture is (rows, cols, 3) of uint8, not {rgb.shape} of {rgb.dtype}")
    rows, cols, _ = rgb.shape
    raw = b"".join(b"\0" + line.tobytes() for line in rgb)
    out = b"\x89PNG\r\n\x1a\n"
    for kind, data in (
        (b"IHDR", struct.pack(">IIBBBBB", cols, rows, 8, 2, 0, 0, 0)),
        (b"IDAT", zlib.compress(raw, 6)),
        (b"IEND", b""),
    ):
        out += struct.pack(">I", len(data)) + kind + data
        out += struct.pack(">I", zlib.crc32(kind + data))
    return out


def data_uri(rgb: np.ndarray) -> str:
    """The PNG as an address an <img> or an SVG <image> takes."""
    return "data:image/png;base64," + base64.b64encode(png(rgb)).decode("ascii")


def rgb_bands(bands: int, wavelengths=None) -> tuple[int, int, int]:
    """The bands to show as red, green and blue: the nearest to 660, 550 and 450 nm when the wavelengths
    are known (nm or micrometres), else fixed places in the range. Three bands are taken as they are."""
    if wavelengths is not None:
        nm = np.asarray(wavelengths, dtype=np.float64)
        nm = nm * 1000 if nm.max() < 100 else nm
        r, g, b = (int(np.argmin(np.abs(nm - at))) for at in RGB_NM)
    elif bands == 3:
        r, g, b = 0, 1, 2
    else:
        r, g, b = (round(share * (bands - 1)) for share in RGB_SHARE)
    return r, g, b


@dataclass(frozen=True)
class Look:
    """Which bands are shown and which value is black and which one white, in each of them."""

    bands: tuple[int, int, int]
    low: tuple[float, float, float]
    high: tuple[float, float, float]

    @classmethod
    def of(cls, cube: np.ndarray, wavelengths=None) -> Look:
        """The look of a cube (rows, cols, bands): percentiles 2 and 98 of its measured pixels."""
        bands = rgb_bands(cube.shape[2], wavelengths)
        ends = []
        for band in bands:
            plane = cube[:, :, band]
            plane = plane[np.isfinite(plane)]
            ends.append(np.percentile(plane, STRETCH) if plane.size else (0.0, 0.0))
        low, high = (tuple(float(e[i]) for e in ends) for i in (0, 1))
        return cls(bands, low, high)  # type: ignore[arg-type]  # three of each, as `bands`

    def draw(self, cube: np.ndarray) -> np.ndarray:
        """(rows, cols, 3) uint8; a pixel without a value is black."""
        some = cube[:, :, list(self.bands)].astype(np.float64)
        low, high = np.asarray(self.low), np.asarray(self.high)
        span = np.where(high > low, high - low, np.inf)  # one value: nothing to stretch
        known = np.isfinite(some)
        share = np.clip((np.where(known, some, low) - low) / span, 0, 1)
        return np.round(share * 255).astype(np.uint8)


def heat(values: np.ndarray, top: float) -> np.ndarray:
    """An error map: 0 is white, `top` and more dark red, no value grey."""
    stops = np.array(HEAT, dtype=np.float64)
    known = np.isfinite(values)
    share = np.where(known, values, 0.0) / top if top > 0 else np.zeros(values.shape)
    at = np.clip(share, 0, 1) * (len(stops) - 1)
    lower = np.minimum(at.astype(int), len(stops) - 2)
    part = (at - lower)[..., None]
    out = np.round(stops[lower] * (1 - part) + stops[lower + 1] * part).astype(np.uint8)
    out[~known] = NOTHING
    return out


def class_colour(k: int) -> tuple[int, int, int]:
    """The colour of class k = 1, 2, ...: hues one golden angle apart, so neighbours differ and no colour
    depends on the number of classes; lightness and saturation change with k as a second difference."""
    hue = (k * 0.6180339887498949) % 1.0
    light = (0.42, 0.60, 0.50)[k % 3]
    strong = (0.85, 0.65)[k % 2]
    r, g, b = colorsys.hls_to_rgb(hue, light, strong)
    return round(r * 255), round(g * 255), round(b * 255)


def classes(labels: np.ndarray) -> np.ndarray:
    """A map of classes (integers; 0 and less = no label) in the colours of `class_colour`."""
    top = max(int(labels.max(initial=0)), 0)
    table = np.array([NOTHING, *(class_colour(k) for k in range(1, top + 1))], dtype=np.uint8)
    return table[np.maximum(labels, 0)]


def thin(img: np.ndarray, side: int) -> tuple[np.ndarray, int]:
    """(every `step`-th row and column so that no side is longer than `side`, step): real pixels, no mean."""
    step = -(-max(img.shape[:2]) // side)
    return (img, 1) if step <= 1 else (img[::step, ::step], step)
