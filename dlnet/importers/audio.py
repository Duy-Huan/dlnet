"""Audio importer: folders of WAV files per class (stdlib `wave` + numpy, 8/16/24/32-bit PCM)."""

from __future__ import annotations

import math
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from .base import Guess, ImportResult, check_ram, safe_walk_files, value_range_of

WAV_EXTS = frozenset({".wav"})


def _wav_header(path: Path) -> tuple[int, int, int, int] | None:
    """(nchannels, sampwidth, framerate, nframes) from WAV header without reading audio frames."""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getnchannels(), wf.getsampwidth(), wf.getframerate(), wf.getnframes()
    except (OSError, wave.Error, EOFError):
        return None


def _decode_pcm(raw: bytes, sampwidth: int, nch: int) -> np.ndarray:
    """Decode 8 / 16 / 24 / 32-bit PCM bytes to float32 in [-1, 1], shape (T, C)."""
    if sampwidth == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        # Sign-extend 24-bit little-endian signed integer into int32
        i32 = (
            b[:, 0].astype(np.int32)
            | (b[:, 1].astype(np.int32) << 8)
            | (b[:, 2].astype(np.int32) << 16)
        )
        i32 = np.where(i32 >= 0x800000, i32 - 0x1000000, i32)
        arr = i32.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        arr = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width {sampwidth} bytes (need 1, 2, 3 or 4)")
    n_samples = len(arr) // max(nch, 1)
    return arr[: n_samples * nch].reshape(n_samples, nch)


def _resample(sig: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Polyphase resampling along axis 0 using scipy.signal.resample_poly."""
    from scipy.signal import resample_poly

    g = math.gcd(int(src_sr), int(dst_sr))
    up, down = int(dst_sr) // g, int(src_sr) // g
    return resample_poly(sig, up, down, axis=0).astype(np.float32)


def _align_length(sig: np.ndarray, target_len: int) -> np.ndarray:
    t = sig.shape[0]
    if t == target_len:
        return sig
    if t > target_len:
        return sig[:target_len]
    pad = np.zeros((target_len - t, sig.shape[1]), dtype=np.float32)
    return np.concatenate([sig, pad], axis=0)


def sniff(path: Path) -> list[Guess]:
    """Detect a folder with 2+ class subfolders containing WAV files."""
    if not path.is_dir():
        return []
    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    class_dirs: list[tuple[str, int]] = []
    for sub in subs:
        dummy: list[tuple[str, str]] = []
        wavs = safe_walk_files(sub, dummy, exts=WAV_EXTS, recursive=False)
        if wavs:
            class_dirs.append((sub.name, len(wavs)))
    if len(class_dirs) < 2:
        return []
    total = sum(c for _, c in class_dirs)
    return [
        Guess(
            importer="audio_wav",
            kind="audio",
            confidence=0.96,
            summary=f"{total} WAV files in {len(class_dirs)} class folders ({', '.join(n for n, _ in class_dirs[:5])})",
            command_hint=command_line("dlnet", "import", str(path), "--as", "audio"),
        )
    ]


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Read WAV files per class folder into `wave`, `y`, `recording`, `sr`."""
    if not path.is_dir():
        raise CliError(
            f"{path}: expected a folder of WAV class subfolders",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    ws = options.get("workspace_root")
    ws_path = Path(ws) if ws else None
    skipped: list[tuple[str, str]] = []
    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    entries: list[tuple[Path, str, tuple[int, int, int, int]]] = []
    for sub in subs:
        if sub.is_symlink():
            skipped.append((sub.name, "symlink folder ignored"))
            continue
        wavs = safe_walk_files(sub, skipped, exts=WAV_EXTS, workspace_root=ws_path, recursive=False)
        for wf in wavs:
            hdr = _wav_header(wf)
            rel = str(wf.relative_to(path))
            if hdr is None or hdr[3] == 0 or hdr[2] <= 0 or hdr[0] <= 0:
                skipped.append((rel, "unreadable or empty WAV header"))
                continue
            entries.append((wf, sub.name, hdr))
    if len({lbl for _, lbl, _ in entries}) < 2:
        raise CliError(
            f"{path}: WAV classification needs at least 2 class subfolders with readable .wav files",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )

    rates = Counter(hdr[2] for _, _, hdr in entries)
    req_sr = int(options["sample_rate"]) if options.get("sample_rate") is not None else None
    choices: dict[str, Any] = {}
    if req_sr is not None and req_sr <= 0:
        raise CliError(f"--sample-rate must be positive, got {req_sr}", error_id="E-OPTION-VALUE")
    if len(rates) > 1 and req_sr is None:
        desc = ", ".join(f"{r} Hz ({c} files)" for r, c in rates.most_common())
        common = rates.most_common(1)[0][0]
        raise CliError(
            f"{path}: mixed WAV sample rates found: {desc}. Pass --sample-rate {common} "
            "to resample all files to one rate",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    target_sr = req_sr or next(iter(rates))
    if len(rates) > 1 or (req_sr is not None and any(r != req_sr for r in rates)):
        choices["sample_rate"] = f"{target_sr} Hz (resampled from {sorted(rates)})"
    else:
        choices["sample_rate"] = f"{target_sr} Hz"

    ch_set = sorted({hdr[0] for _, _, hdr in entries})
    mono = len(ch_set) > 1 or ch_set[0] == 1
    target_ch = 1 if mono else ch_set[0]
    if len(ch_set) > 1:
        choices["channels"] = f"mixed channels {ch_set} averaged to mono"

    # Estimate post-resample lengths before allocating
    est_lengths = [max(1, round(hdr[3] * target_sr / hdr[2])) for _, _, hdr in entries]
    if options.get("duration") is not None:
        dur = float(options["duration"])
        if dur <= 0:
            raise CliError(f"--duration must be positive, got {dur}", error_id="E-OPTION-VALUE")
        target_len = max(1, round(dur * target_sr))
        choices["length"] = f"{target_len} samples ({dur:g}s, requested --duration)"
    elif len(set(est_lengths)) == 1:
        target_len = est_lengths[0]
    else:
        target_len = int(np.median(est_lengths))
        choices["length"] = f"{target_len} samples (median; shorter padded, longer truncated)"

    check_ram(
        len(entries) * target_len * target_ch * 4,
        options,
        what=f"{len(entries)} WAV files ({target_len} samples x {target_ch} ch)",
    )

    waves: list[np.ndarray] = []
    labels: list[str] = []
    recordings: list[str] = []
    used_files: list[Path] = []
    for wf, lbl, (nch, sw, sr, nframes) in entries:
        rel = str(wf.relative_to(path))
        try:
            with wave.open(str(wf), "rb") as fh:
                raw = fh.readframes(nframes)
            sig = _decode_pcm(raw, sw, nch)
        except (OSError, wave.Error, ValueError) as e:
            skipped.append((rel, f"unreadable WAV data ({e})"))
            continue
        if mono and sig.shape[1] > 1:
            sig = sig.mean(axis=1, keepdims=True)
        if sr != target_sr:
            sig = _resample(sig, sr, target_sr)
        sig = _align_length(sig, target_len)
        waves.append(sig[:, 0] if target_ch == 1 else sig)
        labels.append(lbl)
        recordings.append(rel)
        used_files.append(wf)

    if not waves:
        raise CliError(f"{path}: no readable WAV files", EXIT_DATA, error_id="E-DATA-UNUSABLE")
    wave_arr = np.stack(waves, axis=0).astype(np.float32)
    y_arr = np.array(labels, dtype=str)
    rec_arr = np.array(recordings, dtype=str)
    return ImportResult(
        kind="audio",
        importer="audio_wav",
        output_format="npz",
        arrays={
            "wave": wave_arr,
            "y": y_arr,
            "recording": rec_arr,
            "sr": np.array(target_sr, dtype=np.int64),
        },
        n_samples=len(wave_arr),
        classes=dict(sorted(Counter(labels).items())),
        shape_summary=f"{tuple(wave_arr.shape)} {wave_arr.dtype} @ {target_sr} Hz",
        value_range=value_range_of(wave_arr),
        skipped=skipped,
        choices=choices,
        source_files=used_files,
    )
