"""Self-contained date parsing and time-ordered tabular splitting (copied into exported tabular packages).

Requires only the standard library, numpy, pandas and sibling `core.py` (no imports from `dlnet`).
Used by `TabularPlugin`, exported `train.py`, `inference.py` (`predict.py`), `baselines.ipynb`, and
`dlnet/importers/tables.py` so search, retraining, prediction and forecasting share one date parser
and one timestamp-boundary split.
"""

from __future__ import annotations

import re
import warnings as _warnings
from typing import Any

import numpy as np

# Year-first ISO-like: 2024-12-25 or 2024/12/25[T 12:30:00...]
_YMD_RE = re.compile(
    r"^\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})"
    r"(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?)?\s*$"
)
# Day/Month/Year or Month/Day/Year: 25/12/2024, 12-25-2024, 25.12.2024, with optional time
_DMY_MDY_RE = re.compile(
    r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})"
    r"(?:[T\s]\d{1,2}:\d{2}(?::\d{2})?(?:\.\d+)?)?\s*$"
)
# Year-Month only: 2024-12
_YM_RE = re.compile(r"^\s*(\d{4})[-/](\d{1,2})\s*$")
# Named month: Jan 12, 2024 or 12 Jan 2024
_NAMED_RE = re.compile(
    r"^\s*(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{1,2},?\s+\d{4}"
    r"|\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*,?\s+\d{4})\s*$",
    re.IGNORECASE,
)

MAX_BAD_DATE_FRAC = 0.05


def _infer_slash_order(values: list[str], col_name: str) -> tuple[str | None, str | None]:
    """Scan all `A/B/C` date strings to decide `dmy` vs `mdy`, or raise if every row is ambiguous."""
    pairs: list[tuple[int, int]] = []
    for v in values:
        m = _DMY_MDY_RE.match(v)
        if m:
            pairs.append((int(m.group(1)), int(m.group(2))))
    if not pairs or len(pairs) / max(len(values), 1) < 0.5:
        return None, None
    max_a = max(a for a, _ in pairs)
    max_b = max(b for _, b in pairs)
    if max_a > 12 and max_b <= 12:
        return "dmy", f"parsed {col_name!r} as day/month/year (day-first, decided from values > 12)"
    if max_b > 12 and max_a <= 12:
        return (
            "mdy",
            f"parsed {col_name!r} as month/day/year (month-first, decided from values > 12)",
        )
    if max_a <= 12 and max_b <= 12:
        if any(a != b for a, b in pairs):
            sample = next(
                v for v in values if (m := _DMY_MDY_RE.match(v)) and m.group(1) != m.group(2)
            )
            raise ValueError(
                f"dates in column {col_name!r} are ambiguous (every row has both fields <= 12, "
                f"e.g. {sample!r}): pass --date-format dmy (day/month/year) or --date-format mdy "
                "(month/day/year)"
            )
        return "dmy", f"parsed {col_name!r} as day/month/year (all day and month numbers are equal)"
    return None, None


def parse_dates(
    series: Any,
    col_name: str = "date",
    *,
    date_format: str = "auto",
    strict: bool = True,
) -> tuple[Any, str, str | None]:
    """Parse a pandas Series into timestamps (or numeric time) with whole-column DMY/MDY detection.

    Returns `(parsed_series, resolved_format, note)`. When `strict=True`, refuses ambiguous
    day/month columns (asks for `--date-format`) and refuses when more than 5% of non-empty
    values cannot be parsed (never silently drops hundreds of rows).
    """
    import pandas as pd

    if pd.api.types.is_datetime64_any_dtype(series):
        return series, "datetime", None
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce"), "numeric", None

    fmt = (date_format or "auto").strip()
    nonnull = series.dropna().astype(str).str.strip()
    values = nonnull.tolist()
    note: str | None = None
    resolved = fmt

    if fmt == "auto":
        inferred, note = _infer_slash_order(values, col_name)
        if inferred is not None:
            resolved = inferred
        elif (
            values
            and sum(bool(_YMD_RE.match(v) or _YM_RE.match(v)) for v in values) / len(values) >= 0.5
        ):
            resolved = "ymd"
        else:
            resolved = "mixed"

    with _warnings.catch_warnings():
        _warnings.simplefilter("ignore")
        if resolved == "dmy":
            parsed = pd.to_datetime(series, dayfirst=True, format="mixed", errors="coerce")
        elif resolved == "mdy":
            parsed = pd.to_datetime(series, dayfirst=False, format="mixed", errors="coerce")
        elif resolved in ("ymd", "iso"):
            parsed = pd.to_datetime(series, format="ISO8601", errors="coerce")
            if parsed.isna().sum() > series.isna().sum():
                parsed = pd.to_datetime(series, yearfirst=True, format="mixed", errors="coerce")
        elif resolved == "mixed":
            parsed = pd.to_datetime(series, format="mixed", errors="coerce")
        else:
            try:
                parsed = pd.to_datetime(series, format=resolved, errors="coerce")
            except ValueError as e:  # a pattern pandas cannot read, e.g. %Q
                raise ValueError(
                    f"--date-format {resolved!r} is not a date pattern ({e}); "
                    "pass dmy, mdy, ymd, or a strftime pattern such as %d/%m/%Y"
                ) from None

    n_nonnull = int(series.notna().sum())
    n_bad = int((series.notna() & parsed.isna()).sum())
    if strict and n_nonnull > 0 and n_bad / n_nonnull > MAX_BAD_DATE_FRAC:
        bad_vals = series[series.notna() & parsed.isna()].astype(str).unique()[:4].tolist()
        raise ValueError(
            f"column {col_name!r}: {n_bad} of {n_nonnull} non-empty rows "
            f"({100.0 * n_bad / n_nonnull:.1f}%) could not be parsed as dates (e.g. {bad_vals}); "
            "pass --date-format dmy, mdy, ymd, or a strftime pattern such as %d/%m/%Y"
        )
    return parsed, resolved, note


def detect_date_columns(df: Any) -> list[str]:
    """Column names holding dates/timestamps (ISO, DD/MM/YYYY, MM/DD/YYYY, DD.MM.YYYY, named months)."""
    import pandas as pd

    found: list[str] = []
    for col in df.columns:
        name = str(col)
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            if s.dropna().nunique() >= 3:
                found.append(name)
            continue
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        sample = s.dropna().astype(str).str.strip().head(200)
        if len(sample) < 3 or sample.nunique() < 3:
            continue
        vals = sample.tolist()
        matches = sum(
            bool(_YMD_RE.match(v) or _DMY_MDY_RE.match(v) or _YM_RE.match(v) or _NAMED_RE.match(v))
            for v in vals
        )
        if matches / len(vals) < 0.8:
            continue
        # Validate actual calendar dates (testing dayfirst=True if slash/dot dates fail default)
        try:
            parsed, _fmt, _note = parse_dates(sample, name, date_format="auto", strict=False)
        except ValueError:
            # Ambiguous DMY/MDY where all fields <= 12 is still a genuine date column!
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                parsed = pd.to_datetime(sample, dayfirst=True, format="mixed", errors="coerce")
        if parsed.notna().mean() >= 0.8 and parsed.dropna().nunique() >= 3:
            found.append(name)
    return found


def time_split_indices(
    ts_sorted: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """60/20/20 split on sorted timestamps without ever splitting identical timestamps across a cut.

    Returns `(tr, va, te, units)` where `units = {"va": int64 array, "te": int64 array}` assigns
    one integer timestamp-group id per unique timestamp in the order of `yva` / `yte`.
    """
    n = len(ts_sorted)
    uniq, inv = np.unique(ts_sorted, return_inverse=True)
    if len(uniq) < 3:
        raise ValueError("need at least 3 distinct timestamps for a time-ordered split")

    # Change points where timestamp changes (indices in 1..n-1)
    changes = np.flatnonzero(inv[1:] != inv[:-1]) + 1

    def _next_change(target: int, lo_idx: int, hi_idx: int) -> int:
        valid = changes[(changes > lo_idx) & (changes < hi_idx)]
        after = valid[valid >= target]
        if len(after):
            return int(after[0])
        return int(valid[-1])

    # Reserve at least 2 distinct timestamps after `a` (so val and test each get >= 1 timestamp)
    last_change = int(changes[-1])
    a = _next_change(int(0.6 * n), 0, last_change)
    b = _next_change(max(int(0.8 * n), a + 1), a, n)
    tr = np.arange(0, a, dtype=np.int64)
    va = np.arange(a, b, dtype=np.int64)
    te = np.arange(b, n, dtype=np.int64)
    units = {"va": inv[va].astype(np.int64), "te": inv[te].astype(np.int64)}
    return tr, va, te, units


def _elapsed_from_origin(ts: Any, origin: Any, time_kind: str) -> np.ndarray:
    import pandas as pd

    if time_kind == "datetime":
        orig_ts = pd.Timestamp(origin)
        return ((ts - orig_ts).dt.total_seconds()).to_numpy(dtype=np.float32, copy=True)
    return (ts - float(origin)).to_numpy(dtype=np.float32, copy=True)


def _resolve_core(core_mod: Any) -> Any:
    if core_mod is not None:
        return core_mod
    if __package__:
        from . import core

        return core
    import core  # type: ignore[no-redef]

    return core


def load_csv_time(
    path: str,
    target: str,
    time_col: str,
    *,
    date_format: str = "auto",
    warnings: list[str] | None = None,
    core_mod: Any = None,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    tuple[np.ndarray, np.ndarray, np.ndarray],
    dict[str, np.ndarray],
    dict[str, Any],
]:
    """Load CSV, sort by `time_col`, encode features identically to `core.load_csv`, and compute
    a timestamp-boundary 60/20/20 split without future leakage."""
    import pandas as pd

    core_mod = _resolve_core(core_mod)

    def warn(msg: str) -> None:
        print(f"[load] {msg}")
        if warnings is not None:
            warnings.append(msg)

    df = core_mod.read_table(path)
    targets = core_mod.target_names(target)
    for t in targets:
        if t not in df.columns:
            raise ValueError(
                f"--target {t!r} is not a column of {path}; columns: {list(df.columns)}"
            )
    if time_col not in df.columns:
        raise ValueError(
            f"--time {time_col!r} is not a column of {path}; columns: {list(df.columns)}"
        )
    if time_col in targets:
        raise ValueError(f"--time {time_col!r} cannot be the same as --target {target!r}")

    df = df.dropna(subset=targets).reset_index(drop=True)
    ts, resolved_fmt, note = parse_dates(
        df[time_col], time_col, date_format=date_format, strict=True
    )
    if note:
        warn(note)
    bad_t = int(ts.isna().sum())
    if bad_t:
        warn(f"column {time_col!r}: {bad_t} row(s) with unparseable time value dropped")
        keep = ts.notna()
        df = df[keep].reset_index(drop=True)
        ts = ts[keep].reset_index(drop=True)
    if ts.nunique() < 3:
        raise ValueError(
            f"--time {time_col!r}: need at least 3 distinct timestamps for a time-ordered split"
        )

    order = np.argsort(ts.to_numpy(), kind="mergesort")
    df = df.iloc[order].reset_index(drop=True)
    ts_sorted = ts.iloc[order].reset_index(drop=True)

    is_dt = bool(pd.api.types.is_datetime64_any_dtype(ts_sorted))
    time_kind = "datetime" if is_dt else "numeric"
    origin: Any = ts_sorted.iloc[0].isoformat() if is_dt else float(ts_sorted.iloc[0])
    elapsed = _elapsed_from_origin(ts_sorted, origin, time_kind)

    y = (
        df[targets[0]].to_numpy(copy=True)
        if len(targets) == 1
        else df[targets].to_numpy(np.float32, copy=True)
    )
    feats = df.drop(columns=targets).copy()
    feats[time_col] = elapsed

    # Same numeric-text cleaning as core.load_csv
    comma = "decimal" in core_mod.table_format(path)
    text_cols = [
        c
        for c in feats.columns
        if not pd.api.types.is_numeric_dtype(feats[c]) and not pd.api.types.is_bool_dtype(feats[c])
    ]
    for c in text_cols:
        num = core_mod._to_numbers(feats[c], comma)
        n, ok = int(feats[c].notna().sum()), int(num.notna().sum())
        if n and ok / n >= 0.9:
            warn(
                f"column {c!r} is numeric with {n - ok} non-numeric value(s); those are treated as missing"
            )
            feats[c] = num

    X_df = pd.get_dummies(feats).apply(pd.to_numeric, errors="coerce").astype("float32")
    X = X_df.to_numpy(dtype=np.float32, copy=True)  # copy=True avoids pandas 3 read-only views
    inf = core_mod._no_number(X)
    if inf.any():
        X[inf] = np.nan
    cols = list(X_df.columns)

    tr, va, te, units = time_split_indices(ts_sorted.to_numpy())
    meta = {
        "time_column": time_col,
        "date_format": resolved_fmt,
        "time_origin": origin,
        "time_kind": time_kind,
    }
    warn(f"split in time order by {time_col!r} (oldest 60% train, next 20% val, newest 20% test)")
    return X, y, cols, (tr, va, te), units, meta


def prepare_time_ordered(
    path: str,
    target: str,
    time_col: str,
    task: Any,
    *,
    seed: int = 0,
    date_format: str = "auto",
    warnings: list[str] | None = None,
    core_mod: Any = None,
) -> dict:
    """Load, time-sort, and run `core.prepare(..., split=(tr, va, te))` with `d["units"]`."""
    core_mod = _resolve_core(core_mod)

    warns = list(warnings or [])
    X, y, cols, split, units, meta = load_csv_time(
        path, target, time_col, date_format=date_format, warnings=warns, core_mod=core_mod
    )
    notes: list[str] = []
    if callable(task):
        task, notes = task(y)
    d = core_mod.prepare(X, y, task, seed=seed, split=split)
    d["units"] = units
    d["split"]["unit"] = f"timestamp of {time_col}"
    d["preprocess"].update(columns=cols, target=target, **meta)
    d["warnings"] = warns + d.get("warnings", []) + notes
    return d


def load_features_time(path: str, pre: dict[str, Any], core_mod: Any = None) -> np.ndarray:
    """Build prediction features matching training `pre["columns"]` for a raw CSV with `time_column`."""
    core_mod = _resolve_core(core_mod)

    columns: list[str] = list(pre["columns"])
    target = pre.get("target")
    time_col = str(pre["time_column"])
    skip = core_mod.target_names(target) if target else []
    header = [str(c) for c in core_mod.read_table(path, nrows=0).columns if str(c) not in skip]
    owner: dict[str, str] = {}
    for name in columns:
        bases = [c for c in header if c not in columns and name.startswith(f"{c}_")]
        if name not in header and bases:
            owner[name] = max(bases, key=len)
    absent = [c for c in columns if c not in header and c not in owner]
    if len(absent) == len(columns):
        raise ValueError(
            f"{path} has none of the columns the model was trained on: {', '.join(columns[:20])}"
        )
    df = core_mod.read_table(path, dtype=dict.fromkeys(owner.values(), str))
    comma = "decimal" in core_mod.table_format(path)

    time_vals: np.ndarray | None = None
    if time_col in header:
        ts, _fmt, _note = parse_dates(
            df[time_col], time_col, date_format=str(pre.get("date_format") or "auto"), strict=False
        )
        time_vals = _elapsed_from_origin(
            ts, pre["time_origin"], str(pre.get("time_kind") or "datetime")
        )

    X = np.full((len(df), len(columns)), np.nan, dtype=np.float32)
    for j, name in enumerate(columns):
        if name == time_col and time_vals is not None:
            X[:, j] = time_vals
        elif name in owner:
            X[:, j] = (df[owner[name]] == name[len(owner[name]) + 1 :]).to_numpy(dtype=np.float32)
        elif name in header:
            num = core_mod._to_numbers(df[name], comma)
            X[:, j] = num.to_numpy(dtype=np.float32, na_value=np.nan)
    X[core_mod._no_number(X)] = np.nan
    return X
