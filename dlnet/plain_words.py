"""Tasks, metrics and samples in words that need no machine learning (`dlnet start`, the first run of the
dashboard, the head of leaderboard.md). One place, so a run is described the same way everywhere.
tests/test_plain_words.py proves that every task, metric and plugin has its words."""

from __future__ import annotations

from dataclasses import dataclass

# what is learned; {what} stands for "`price`" or "a number for every picture", filled in by dlnet/understood.py
TASKS = {
    "classification": "predict a class",
    "regression": "predict a number",
    "multilabel": "say for each of several labels whether it applies",
    "segmentation": "give every pixel a class",
    "reconstruction": "describe every picture by a short code and draw it again from that code (an autoencoder); "
    "nothing is predicted",
    "anomaly": "tell unusual samples from normal ones after seeing normal ones only",
    "forecasting": "predict the next values of a series from the last ones",
    "super_resolution": "make a small image larger, with the detail that was lost; the small images are made from "
    "yours, so the truth is known",
    "fusion": "make a sharp image with many bands from a coarse one with many bands and a sharp one with few",
    "denoising": "remove noise; the noise is added to your images, so the clean truth is known",
    "deblurring": "undo blur; the blur is added to your images, so the sharp truth is known",
    "real_pairs": "turn the degraded images into the clean ones of the same name",
}


@dataclass(frozen=True)
class Metric:
    name: str  # what is measured
    error: bool = False  # stored with a minus sign, so that a larger score is better
    form: str = ""  # "%": a share, printed in per cent; else the unit

    @property
    def better(self) -> str:
        return "lower is better" if self.error else "higher is better"


METRICS = {
    "accuracy": Metric("share of right answers", form="%"),
    "balanced_accuracy": Metric("share of right answers, every class counted equally", form="%"),
    "f1_macro": Metric("F1, mean over the labels: 1 = every label found and no false one"),
    "kappa": Metric("agreement beyond chance (Cohen's kappa): 0 = guessing, 1 = perfect"),
    "miou": Metric("overlap of the predicted and the true areas (IoU, mean over the classes)", form="%"),
    "auroc": Metric("how well unusual and normal samples are told apart (area under the ROC curve): "
                    "0.5 = guessing, 1 = perfect"),
    "average_precision": Metric("how clean the list of the most suspicious samples is (average precision): 1 = perfect"),
    "neg_rmse": Metric("typical error", error=True),
    "neg_mse": Metric("mean squared error of the redrawn pictures (0 = exact copy; about 1 = no better than the mean)",
                      error=True),
    "psnr": Metric("closeness to the true image (PSNR in decibels; 3 dB more = half the squared error)", form="dB"),
}  # fmt: skip

# what one sample is, and how a part of the samples that belongs together is called
SAMPLES = {
    "tabular": "row",
    "image_classification": "picture",
    "image_segmentation": "picture",
    "image_reconstruction": "picture",
    "image_restoration": "picture",
    "hsi": "labelled pixel",
    "hsi_sr": "cube",
    "timeseries": "series",
    "audio": "recording",
    "volume": "volume",
    "forecasting": "time step",
    "anomaly": "sample",
    "text": "text",
    "pointset": "object",
    "video": "clip",
    "graph": "graph",
    "recsys": "rating",
}


def metric(name: str) -> Metric:
    return METRICS.get(name) or Metric(name, error=name.startswith("neg_"))


def digits3(value: float) -> str:
    """Three meaningful digits, without an exponent for everyday numbers: 104, 9.71, 0.0123."""
    if value == 0 or not 1e-4 <= abs(value) < 1e7:
        return f"{value:.3g}"
    text = f"{float(f'{value:.3g}'):.10f}".rstrip("0").rstrip(".")
    return f"{int(float(text)):,}" if abs(value) >= 1000 else text


def shown(name: str, score: float) -> str:
    """A stored score as a reader sees it: errors positive, shares in per cent."""
    m = metric(name)
    value = -score if m.error else score
    if m.form == "%":
        return f"{digits3(100 * value)} %"
    return f"{digits3(value + 0.0)} {m.form}".strip()


def several(n: int, noun: str) -> str:
    """`1 picture`, `20 pictures`."""
    if n == 1 or noun == "series":
        return f"{n:,} {noun}"
    return f"{n:,} {noun[:-1]}ies" if noun.endswith("y") else f"{n:,} {noun}s"
