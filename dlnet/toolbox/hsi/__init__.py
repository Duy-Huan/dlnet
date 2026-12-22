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
from .enhance import band_selection, mnf_denoise, pansharpen_brovey, pansharpen_pca
from .io import colorize, read_cube, resample_bands, select_bands
from .matching import ace, cem, matched_filter, ppi, sam_classify
from .segment import slic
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
        (
            "hsi.cem",
            cem,
            "Constrained Energy Minimization (CEM) target detector from the sample correlation matrix.",
            "scores = cem(cube, target_spectrum)",
            "Harsanyi (1993), PhD thesis, UMBC; Chang (2003), Kluwer, Ch. 12",
            "hsi/target_detection",
        ),
        (
            "hsi.matched_filter",
            matched_filter,
            "Matched filter (MF) target detector: 1 at the target, 0 at the background mean.",
            "scores = matched_filter(cube, target_spectrum)",
            "Manolakis, Marden & Shaw (2003), Lincoln Lab. J. 14(1):79-116",
            "hsi/target_detection",
        ),
        (
            "hsi.ace",
            ace,
            "Adaptive Coherence/Cosine Estimator (ACE) target detector with scores in [0, 1].",
            "scores = ace(cube, target_spectrum)",
            "Kraut, Scharf & McWhorter (2001), IEEE TSP 49(1):1-16",
            "hsi/target_detection",
        ),
        (
            "hsi.sam_classify",
            sam_classify,
            "Classify pixels by the smallest spectral angle to a spectral library, with an optional threshold.",
            "labels, angle = sam_classify(cube, library, threshold=0.1)",
            "Kruse et al. (1993), RSE 44(2-3):145-163",
            "hsi/classify_sam_library",
        ),
        (
            "hsi.ppi",
            ppi,
            "Pixel Purity Index (PPI) endmember extraction by counting extreme projections on random skewers.",
            "endmembers, coords, counts = ppi(cube, n_endmembers=4, n_skewers=1000, seed=0)",
            "Boardman, Kruse & Green (1995), JPL Publication 95-1",
            "hsi/unmixing_abundance",
        ),
        (
            "hsi.band_selection",
            band_selection,
            "Keep the best bands by variance ranking or by mutual information with class labels.",
            "idx, scores = band_selection(cube, 20, method='mutual_info', labels=gt)",
            "Chang et al. (1999), IEEE TGRS 37(6):2631-2641; Guo et al. (2006), IEEE GRSL 3(4):522-526",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.mnf_denoise",
            mnf_denoise,
            "Denoise a cube by keeping the top-k MNF components and inverting the transform.",
            "clean = mnf_denoise(cube, n_components=10)",
            "Green et al. (1988), IEEE TGRS 26(1):65-74",
            "hsi/preprocess_denoise_band_selection",
        ),
        (
            "hsi.pansharpen_brovey",
            pansharpen_brovey,
            "Brovey pansharpening: scale every band by the panchromatic-to-band-mean ratio.",
            "fused = pansharpen_brovey(ms_upsampled, pan)",
            "Gillespie, Kahle & Walker (1987), RSE 22(3):343-365",
            "hsi/pansharpen",
        ),
        (
            "hsi.pansharpen_pca",
            pansharpen_pca,
            "PCA-substitution pansharpening: replace PC1 by the mean/std-matched panchromatic image.",
            "fused = pansharpen_pca(ms_upsampled, pan)",
            "Chavez, Sides & Anderson (1991), PE&RS 57(3):295-303",
            "hsi/pansharpen",
        ),
        (
            "hsi.slic",
            slic,
            "SLIC superpixels computed on the leading PCA components of a cube (pure NumPy).",
            "segments = slic(cube, n_segments=200, compactness=10.0)",
            "Achanta et al. (2012), IEEE TPAMI 34(11):2274-2282",
            "hsi/superpixels",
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
    "ace",
    "band_selection",
    "cem",
    "colorize",
    "fcls",
    "isodata",
    "matched_filter",
    "mnf",
    "mnf_denoise",
    "nfindr",
    "pansharpen_brovey",
    "pansharpen_pca",
    "pca",
    "ppi",
    "read_cube",
    "register_hsi",
    "resample_bands",
    "rx_detector",
    "sam",
    "sam_classify",
    "select_bands",
    "sid",
    "slic",
    "spectral_index",
]
