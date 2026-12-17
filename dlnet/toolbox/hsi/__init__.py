"""Hyperspectral Imaging (HSI) domain toolbox for DLNet.

Plain NumPy/SciPy implementations of classical HSI I/O, visualization, spectral
preprocessing, transforms, matching, indices, unmixing, anomaly detection, and
clustering. Each function cites its reference paper in its docstring.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ..registry import DEFAULT_REGISTRY, Registry
from .detect import isodata, rx_detector
from .io import colorize, read_cube, resample_bands, select_bands
from .spectral import sam, sid, spectral_index
from .transform import mnf, pca
from .unmixing import fcls, nfindr


def register_hsi(registry: Registry = DEFAULT_REGISTRY) -> None:
    """Register all built-in HSI toolbox functions on ``registry``."""
    specs: list[tuple[str, Callable[..., Any], str, str, str, str]] = [
        (
            "hsi.read_cube",
            read_cube,
            "Read a 3D [H, W, B] hyperspectral cube from .npy or .mat with optional .hdr/.json header.",
            "cube, meta = read_cube('scene.mat', header='scene.hdr')",
            "ENVI Header Format Specification",
            "hsi/indian_pines",
        ),
        (
            "hsi.colorize",
            colorize,
            "Render a 3-channel RGB, CIR, or SWIR/NIR false-colour float32 image with percentile stretch.",
            "rgb = colorize(cube, mode='rgb', wavelengths=wls)",
            "Richards (2022), Ch. 4",
            "hsi/indian_pines",
        ),
        (
            "hsi.select_bands",
            select_bands,
            "Select spectral bands by integer indices, boolean mask, or wavelength range.",
            "sub = select_bands(cube, wavelengths=wls, wl_range=(500.0, 900.0))",
            "Richards (2022), Ch. 10",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.resample_bands",
            resample_bands,
            "Resample a cube's spectral axis to new wavelengths via linear or Gaussian FWHM interpolation.",
            "res = resample_bands(cube, src_wls, dst_wls, method='linear')",
            "Kruse et al. (1993), RSE 44(2-3):145-163",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.pca",
            pca,
            "Principal Component Analysis along the spectral axis of a [H, W, B] cube.",
            "scores, comps, evr = pca(cube, n_components=10)",
            "Hotelling (1933); Jolliffe (2002)",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.mnf",
            mnf,
            "Minimum Noise Fraction transform ordered by descending signal-to-noise ratio.",
            "trans, mat, snr = mnf(cube, n_components=10)",
            "Green et al. (1988), IEEE TGRS 26(1):65-74",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.sam",
            sam,
            "Spectral Angle Mapper (SAM) angle in radians between spectra.",
            "angles = sam(cube, reference_spectrum)",
            "Kruse et al. (1993), RSE 44(2-3):145-163",
            "hsi/classify_sam_library",
        ),
        (
            "hsi.sid",
            sid,
            "Spectral Information Divergence (SID) symmetric KL divergence between non-negative spectra.",
            "div = sid(cube, reference_spectrum)",
            "Chang (2000), IEEE Trans. Info. Theory 46(5):1927-1932",
            "hsi/classify_sam_library",
        ),
        (
            "hsi.spectral_index",
            spectral_index,
            "Compute normalized-difference spectral indices (NDVI, NDWI, NDBI, NBR, or custom band pair).",
            "ndvi = spectral_index(cube, 'ndvi', wavelengths=wls)",
            "Rouse et al. (1974); McFeeters (1996); Zha et al. (2003); Key & Benson (2006)",
            "hsi/spectral_indices",
        ),
        (
            "hsi.nfindr",
            nfindr,
            "N-FINDR autonomous endmember extraction by maximizing simplex volume.",
            "endmembers, coords = nfindr(cube, n_endmembers=4, seed=0)",
            "Winter (1999), Proc. SPIE 3753:266-275",
            "hsi/unmixing_abundance",
        ),
        (
            "hsi.fcls",
            fcls,
            "Fully Constrained Least Squares (FCLS) linear spectral abundance estimation (ANC + ASC).",
            "abundances = fcls(cube, endmembers)",
            "Heinz & Chang (2001), IEEE TGRS 39(3):529-545",
            "hsi/unmixing_abundance",
        ),
        (
            "hsi.rx_detector",
            rx_detector,
            "Global Reed-Xiaoli (RX) Mahalanobis anomaly detector.",
            "scores = rx_detector(cube, reg=1e-6)",
            "Reed & Yu (1990), IEEE TASSP 38(10):1760-1770",
            "hsi/target_detection",
        ),
        (
            "hsi.isodata",
            isodata,
            "Simple SLIC-free ISODATA unsupervised spectral clustering with prune, split, and merge.",
            "labels, centroids = isodata(cube, n_clusters=5, seed=0)",
            "Ball & Hall (1965); Tou & Gonzalez (1974)",
            "hsi/indian_pines",
        ),
    ]
    for name, fn, summary, example, citation, topic in specs:
        registry.register(
            name,
            domain="hsi",
            summary=summary,
            example=example,
            citation=citation,
            topic=topic,
        )(fn)


__all__ = [
    "colorize",
    "fcls",
    "isodata",
    "mnf",
    "nfindr",
    "pca",
    "read_cube",
    "register_hsi",
    "resample_bands",
    "rx_detector",
    "sam",
    "select_bands",
    "sid",
    "spectral_index",
]
