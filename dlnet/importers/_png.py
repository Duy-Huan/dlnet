"""Image reading: pure-Python 8-bit PNG (grey / RGB / RGBA) without Pillow, plus Pillow fallback
and explicit size/channel alignment.

PNG specification: ISO/IEC 15948 (W3C PNG 2nd Ed.), sections 5 (datastream), 9 (filtering:
None=0, Sub=1, Up=2, Average=3, Paeth=4), 11.2.2 (IHDR).
"""

from __future__ import annotations

import struct
import zlib
from pathlib import Path
from typing import Any

import numpy as np

from . import _deps
from .base import check_ram

PNG_SIG = b"\x89PNG\r\n\x1a\n"
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tif", ".tiff"})
_PNG_CHANNELS = {0: 1, 2: 3, 6: 4}


def png_ihdr(path: Path) -> tuple[int, int, int, int, int] | None:
    """Read (width, height, bit_depth, color_type, interlace) from the first 33 bytes of a PNG."""
    try:
        head = path.read_bytes()[:33]
    except OSError:
        return None
    if len(head) < 33 or head[:8] != PNG_SIG or head[12:16] != b"IHDR":
        return None
    w, h, depth, ctype, comp, flt, interlace = struct.unpack(">IIBBBBB", head[16:29])
    if w == 0 or h == 0 or comp != 0 or flt != 0:
        return None
    return w, h, depth, ctype, interlace


def image_header_shape(path: Path) -> tuple[int, int, int] | None:
    """Cheap (H, W, C) from image headers without decoding pixels (respects EXIF orientation)."""
    if path.suffix.lower() == ".png":
        ihdr = png_ihdr(path)
        if ihdr is not None:
            w, h, _depth, ctype, _interlace = ihdr
            c = _PNG_CHANNELS.get(ctype, 3)
            return h, w, c
    if _deps.has("PIL"):
        from PIL import Image

        try:
            with Image.open(path) as im:
                w, h = im.size
                orient = im.getexif().get(274, 1)
                if orient in (5, 6, 7, 8):
                    w, h = h, w
                c = len(im.getbands())
                return h, w, c
        except OSError:
            return None
    return None


def _running(row: list[int], up: list[int], bpp: int, ftype: int) -> list[int]:
    """The filters 3 (Average) and 4 (Paeth) of one row."""
    for x in range(len(row)):
        left, above = row[x - bpp] if x >= bpp else 0, up[x]
        if ftype == 3:
            guess = (left + above) >> 1
        else:
            corner = up[x - bpp] if x >= bpp else 0
            pa, pb, pc = abs(above - corner), abs(left - corner), abs(left + above - 2 * corner)
            guess = left if pa <= pb and pa <= pc else above if pb <= pc else corner
        row[x] = (row[x] + guess) & 0xFF
    return row


def _unfilter_scanlines(raw: bytes, h: int, stride: int, bpp: int) -> np.ndarray:
    """Undo PNG row filters (0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth) in uint8."""
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(h, stride + 1)
    out = np.empty((h, stride), dtype=np.uint8)
    prev: np.ndarray = np.zeros(stride, dtype=np.int16)
    cur: np.ndarray
    for y in range(h):
        ftype = int(buf[y, 0])
        row = buf[y, 1:].astype(np.int16)
        if ftype == 0:
            cur = row
        elif ftype == 1:
            cur = np.cumsum(row.reshape(-1, bpp), axis=0, dtype=np.int64).ravel() & 0xFF
        elif ftype == 2:
            cur = (row + prev) & 0xFF
        elif ftype in (3, 4):  # a pixel needs the one before it: plain numbers are fastest
            cur = np.array(_running(row.tolist(), prev.tolist(), bpp, ftype), dtype=np.int16)
        else:
            raise ValueError(f"unsupported PNG filter type {ftype}")
        out[y] = cur.astype(np.uint8)
        prev = cur
    return out


def read_png(
    path: Path, *, options: dict[str, Any] | None = None, deep: bool = False
) -> np.ndarray:
    """Decode an 8-bit non-interlaced greyscale / RGB / RGBA PNG without Pillow; with `deep` also grey with
    transparency and 16 bit (uint16)."""
    data = path.read_bytes()
    if len(data) < 8 or data[:8] != PNG_SIG:
        raise ValueError("not a PNG file (bad signature)")
    pos = 8
    w = h = depth = ctype = interlace = 0
    saw_ihdr = False
    idat_parts: list[bytes] = []
    while pos + 8 <= len(data):
        length, tag = struct.unpack(">I4s", data[pos : pos + 8])
        pos += 8
        if pos + length + 4 > len(data):
            raise ValueError("truncated PNG chunk")
        chunk = data[pos : pos + length]
        pos += length + 4  # skip CRC
        if tag == b"IHDR":
            if length != 13:
                raise ValueError("invalid PNG IHDR length")
            w, h, depth, ctype, comp, flt, interlace = struct.unpack(">IIBBBBB", chunk)
            if w == 0 or h == 0 or comp != 0 or flt != 0:
                raise ValueError("invalid PNG header values")
            saw_ihdr = True
        elif tag == b"IDAT":
            idat_parts.append(chunk)
        elif tag == b"IEND":
            break
    if not saw_ihdr:
        raise ValueError("PNG has no IHDR chunk")
    channels = {**_PNG_CHANNELS, 4: 2} if deep else _PNG_CHANNELS
    if depth not in ((8, 16) if deep else (8,)) or ctype not in channels or interlace != 0:
        raise NotImplementedError(
            f"PNG depth={depth} color_type={ctype} interlace={interlace} needs Pillow"
        )
    ch = channels[ctype]
    bpp = ch * depth // 8
    stride = w * bpp
    expected = h * (stride + 1)
    check_ram(expected * 2, options, what=f"PNG {path.name} ({h}x{w}x{ch})")
    dec = zlib.decompressobj()
    raw = dec.decompress(b"".join(idat_parts), expected + 1)
    if len(raw) > expected or dec.unconsumed_tail:
        raise ValueError("PNG image stream is larger than declared in header")
    raw += dec.flush()
    if len(raw) != expected:
        raise ValueError(f"PNG image stream truncated ({len(raw)} of {expected} bytes)")
    pixels = _unfilter_scanlines(raw, h, stride, bpp)
    if depth == 16:
        pixels = np.frombuffer(pixels.tobytes(), dtype=">u2").astype(np.uint16)
    if ch == 1:
        return pixels.reshape(h, w)
    return pixels.reshape(h, w, ch)


def read_image(
    path: Path,
    *,
    options: dict[str, Any] | None = None,
    exif_stats: dict[str, int] | None = None,
) -> np.ndarray:
    """Read an image to a uint8 numpy array `(H, W)` or `(H, W, C)`.

    8-bit grey/RGB/RGBA PNG files are decoded directly without Pillow; other PNG variants and
    other formats (JPEG, BMP, WebP, TIFF) import Pillow lazily and apply EXIF orientation.
    """
    if path.suffix.lower() == ".png":
        try:
            return read_png(path, options=options)
        except NotImplementedError:
            pass
    pil_img = _deps.require("PIL.Image", "Pillow", f"reading {path.suffix or 'image'} files")
    with pil_img.open(path) as im:
        w, h = im.size
        orient = im.getexif().get(274, 1)
        if orient in (5, 6, 7, 8):
            w, h = h, w
        c = len(im.getbands())
        check_ram(w * h * max(c, 1) * 4, options, what=f"image {path.name} ({h}x{w})")
        if orient in (2, 3, 4, 5, 6, 7, 8):
            from PIL import ImageOps

            im = ImageOps.exif_transpose(im)
            if exif_stats is not None:
                exif_stats["rotated"] = exif_stats.get("rotated", 0) + 1
        arr = np.asarray(im)
    if arr.dtype != np.uint8:
        arr = arr.astype(np.float32)
    return arr


def harmonize_channels(img: np.ndarray, target_channels: int) -> np.ndarray:
    """Convert `(H, W)` or `(H, W, C)` to `(H, W, target_channels)` (or `(H, W)` if 1)."""
    if img.ndim == 2:
        if target_channels == 1:
            return img
        return np.repeat(img[:, :, None], target_channels, axis=2)
    c = img.shape[2]
    if target_channels == 1:
        return img.mean(axis=2).astype(img.dtype)
    if c == target_channels:
        return img
    if c == 1:
        return np.repeat(img, target_channels, axis=2)
    if c == 4 and target_channels == 3:
        return img[:, :, :3]
    if c == 3 and target_channels == 4:
        alpha = np.full(img.shape[:2] + (1,), 255 if img.dtype == np.uint8 else 1, dtype=img.dtype)
        return np.concatenate([img, alpha], axis=2)
    return img[:, :, :target_channels]


def _bilinear_resize(arr: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Bilinear resize in pure numpy for `(H, W)` or `(H, W, C)` (no Pillow needed)."""
    h, w = arr.shape[:2]
    if (h, w) == (th, tw):
        return arr
    y = np.linspace(0, h - 1, th)
    x = np.linspace(0, w - 1, tw)
    y0 = np.floor(y).astype(np.int64)
    x0 = np.floor(x).astype(np.int64)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (y - y0)[:, None]
    wx = (x - x0)[None, :]
    src = arr.astype(np.float32)
    if src.ndim == 3:
        wy = wy[:, :, None]
        wx = wx[:, :, None]
    top = src[y0][:, x0] * (1.0 - wx) + src[y0][:, x1] * wx
    bot = src[y1][:, x0] * (1.0 - wx) + src[y1][:, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    if arr.dtype == np.uint8:
        return np.clip(np.round(out), 0, 255).astype(np.uint8)
    return out.astype(arr.dtype)


def _nearest_resize(arr: np.ndarray, th: int, tw: int) -> np.ndarray:
    """Nearest-neighbour resize for integer segmentation masks (preserves class IDs)."""
    h, w = arr.shape[:2]
    if (h, w) == (th, tw):
        return arr
    yi = np.round(np.linspace(0, h - 1, th)).astype(np.int64)
    xi = np.round(np.linspace(0, w - 1, tw)).astype(np.int64)
    return arr[yi][:, xi]


def _center_crop_or_pad(arr: np.ndarray, th: int, tw: int, fill: int = 0) -> np.ndarray:
    """Center crop if larger, center zero/fill pad if smaller."""
    h, w = arr.shape[:2]
    if (h, w) == (th, tw):
        return arr
    out_shape = (th, tw) if arr.ndim == 2 else (th, tw, arr.shape[2])
    out = np.full(out_shape, fill, dtype=arr.dtype)
    sh = min(h, th)
    sw = min(w, tw)
    sy0 = (h - sh) // 2
    sx0 = (w - sw) // 2
    dy0 = (th - sh) // 2
    dx0 = (tw - sw) // 2
    out[dy0 : dy0 + sh, dx0 : dx0 + sw] = arr[sy0 : sy0 + sh, sx0 : sx0 + sw]
    return out


def align_image(
    img: np.ndarray, target_hw: tuple[int, int], mode: str = "resize", *, is_mask: bool = False
) -> np.ndarray:
    """Align image/mask to `target_hw` using an explicit rule: `resize` or `crop`."""
    th, tw = target_hw
    if mode == "crop":
        return _center_crop_or_pad(img, th, tw, fill=-100 if is_mask else 0)
    if mode == "resize":
        return _nearest_resize(img, th, tw) if is_mask else _bilinear_resize(img, th, tw)
    raise ValueError(f"unknown resize mode {mode!r}; expected 'resize' or 'crop'")
