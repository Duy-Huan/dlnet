"""Tabular, Excel, Parquet, free-text CSV and time-series forecasting CSV importers."""

from __future__ import annotations

import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from .. import tabular_time
from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps
from .base import Guess, ImportResult, check_ram, value_range_of

EXCEL_EXTS = frozenset({".xlsx", ".xlsm"})
PARQUET_EXTS = frozenset({".parquet", ".pq"})
CSV_EXTS = frozenset({".csv", ".tsv"})


def detect_date_columns(df: Any) -> list[str]:
    """Column names that hold date/timestamp values (ISO, DMY, MDY, named months)."""
    return tabular_time.detect_date_columns(df)


def detect_text_columns(df: Any, date_cols: set[str] | None = None) -> list[str]:
    """Non-numeric, non-date columns that look like free text (multi-word strings, high cardinality)."""
    import pandas as pd

    skip = date_cols or set()
    found: list[str] = []
    for col in df.columns:
        name = str(col)
        if name in skip:
            continue
        s = df[col]
        if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            continue
        sample = s.dropna().astype(str).head(200)
        if len(sample) < 3:
            continue
        avg_len = float(sample.str.len().mean())
        avg_words = float(sample.str.split().map(len).mean())
        unique_ratio = sample.nunique() / len(sample)
        if (avg_len >= 20.0 and avg_words >= 2.5 and unique_ratio >= 0.3) or (
            avg_words >= 4.0 and avg_len >= 16.0
        ):
            found.append(name)
    return found


def _check_xlsx_safety(path: Path, options: dict[str, Any] | None) -> None:
    """Block zip traversal, zip bombs and XML entity expansion (XXE) before opening with openpyxl."""
    try:
        with zipfile.ZipFile(path, "r") as zf:
            total_uncompressed = 0
            for info in zf.infolist():
                parts = Path(info.filename).parts
                if info.filename.startswith(("/", "\\")) or ".." in parts:
                    raise CliError(
                        f"{path.name}: refused unsafe archive member {info.filename!r}",
                        EXIT_DATA,
                        error_id="E-DATA-UNUSABLE",
                    )
                total_uncompressed += info.file_size
                check_ram(total_uncompressed * 4, options, what=f"Excel file {path.name}")
                if info.filename.lower().endswith(".xml") and info.file_size <= 4 * 1024**2:
                    raw = zf.read(info.filename)
                    if b"<!ENTITY" in raw or b"<!DOCTYPE" in raw:
                        raise CliError(
                            f"{path.name}: refused XML with DOCTYPE/ENTITY declaration in {info.filename}",
                            EXIT_DATA,
                            error_id="E-DATA-UNUSABLE",
                        )
    except zipfile.BadZipFile:
        raise CliError(
            f"{path.name}: not a valid .xlsx archive", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        ) from None


def _read_excel_df(
    path: Path, options: dict[str, Any], nrows: int | None = None
) -> tuple[Any, dict[str, Any]]:
    import pandas as pd

    openpyxl = _deps.require("openpyxl", "openpyxl", "reading Excel (.xlsx) files")
    _check_xlsx_safety(path, options)
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        names = list(wb.sheetnames)
        if not names:
            raise CliError(
                f"{path.name}: workbook has no sheets", EXIT_DATA, error_id="E-DATA-UNUSABLE"
            )
        asked = options.get("sheet")
        if asked is not None:
            if str(asked).isdecimal() and int(asked) < len(names) and str(asked) not in names:
                sheet_name = names[int(asked)]
            elif str(asked) in names:
                sheet_name = str(asked)
            else:
                raise CliError(
                    f"--sheet {asked!r} not found in {path.name}; sheets: {', '.join(names)}",
                    error_id="E-OPTION-VALUE",
                )
        else:
            sheet_name = names[0]
        ws = wb[sheet_name]
        rows: list[list[Any]] = []
        limit = None if nrows is None else nrows + 1
        for i, row in enumerate(ws.iter_rows(values_only=True)):
            if limit is not None and i >= limit:
                break
            if any(v is not None for v in row):
                rows.append(list(row))
    finally:
        wb.close()
    if not rows:
        raise CliError(
            f"{path.name} (sheet {sheet_name!r}): sheet is empty",
            EXIT_DATA,
            error_id="E-DATA-EMPTY",
        )
    header = [str(c) if c is not None else f"col_{j}" for j, c in enumerate(rows[0])]
    df = pd.DataFrame(rows[1:], columns=header)
    meta: dict[str, Any] = {"sheet": sheet_name}
    if len(names) > 1 and options.get("sheet") is None:
        meta["other_sheets"] = names[1:]
    return df, meta


def _read_parquet_df(
    path: Path, options: dict[str, Any], nrows: int | None = None
) -> tuple[Any, dict[str, Any]]:
    pq = _deps.require("pyarrow.parquet", "pyarrow", "reading Parquet (.parquet) files")
    try:
        pf = pq.ParquetFile(path)
        md = pf.metadata
        est = sum(md.row_group(i).total_byte_size for i in range(md.num_row_groups))
    except Exception as e:  # noqa: BLE001
        raise CliError(
            f"{path.name}: cannot read Parquet file ({e})", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        ) from None
    if nrows is not None:
        batches = pf.iter_batches(batch_size=max(nrows, 1))
        first = next(batches, None)
        if first is None:
            import pandas as pd

            return pd.DataFrame(columns=pf.schema_arrow.names), {}
        return first.to_pandas().head(nrows), {}
    check_ram(est * 3, options, what=f"Parquet file {path.name}")
    return pf.read().to_pandas(), {}


def read_table_preview(path: Path, nrows: int = 200) -> tuple[list[str], Any]:
    """Cheaply read header + up to `nrows` rows from CSV, TSV, Excel, or Parquet (for UI preview)."""
    suf = path.suffix.lower()
    if suf in EXCEL_EXTS:
        df, _ = _read_excel_df(path, {}, nrows=nrows)
        return [str(c) for c in df.columns], df
    if suf in PARQUET_EXTS:
        df, _ = _read_parquet_df(path, {}, nrows=nrows)
        return [str(c) for c in df.columns], df
    from .. import core

    df = core.read_table(path, nrows=nrows)
    return [str(c) for c in df.columns], df


def sniff(path: Path) -> list[Guess]:
    """Sniff Excel, Parquet, text CSV and time-series forecasting CSV."""
    if not path.is_file():
        return []
    suf = path.suffix.lower()
    if suf in EXCEL_EXTS:
        return [
            Guess(
                importer="excel",
                kind="tabular",
                confidence=0.95,
                summary=f"Excel workbook ({path.name})",
                command_hint=command_line("dlnet", "import", str(path), "--as", "tabular"),
            )
        ]
    if suf in PARQUET_EXTS:
        return [
            Guess(
                importer="parquet",
                kind="tabular",
                confidence=0.95,
                summary=f"Parquet table ({path.name})",
                command_hint=command_line("dlnet", "import", str(path), "--as", "tabular"),
            )
        ]
    if suf not in CSV_EXTS:
        return []

    from .. import core

    try:
        sample = core.read_table(path, nrows=200)
    except (ValueError, OSError):
        return []
    if sample.empty or sample.shape[1] < 2:
        return []
    cols = [str(c) for c in sample.columns]
    date_cols = detect_date_columns(sample)
    text_cols = detect_text_columns(sample, set(date_cols))
    guesses: list[Guess] = []

    if text_cols:
        import pandas as pd

        other = [c for c in cols if c not in text_cols]
        non_num_only = all(
            not pd.api.types.is_numeric_dtype(sample[c])
            for c in cols
            if c != (other[-1] if other else "")
        )
        conf = 0.93 if (len(cols) <= 3 and non_num_only) else 0.75
        tcol = text_cols[0]
        target = other[-1] if other else ""
        hint_argv = ["dlnet", "import", str(path), "--as", "text", "--text-col", tcol]
        if target:
            hint_argv += ["--target", target]
        guesses.append(
            Guess(
                importer="text_csv",
                kind="text",
                confidence=conf,
                summary=f"CSV with free-text column {tcol!r}"
                + (f" and label {target!r}" if target else ""),
                options={"text_col": tcol, "target": target or None},
                command_hint=command_line(*hint_argv),
            )
        )

    if date_cols:
        import pandas as pd

        dcol = date_cols[0]
        date_set = set(date_cols)
        num_cols = [
            str(c)
            for c in sample.columns
            if str(c) not in date_set and pd.api.types.is_numeric_dtype(sample[c])
        ]
        cat_cols = [str(c) for c in sample.columns if str(c) not in (*date_cols, *num_cols)]
        if num_cols:
            hint_argv = ["dlnet", "import", str(path), "--as", "forecasting", "--time", dcol]
            if cat_cols:
                hint_argv += ["--series", cat_cols[0]]
            hint_argv += ["--target", num_cols[-1]]
            guesses.append(
                Guess(
                    importer="forecast_csv",
                    kind="forecasting",
                    confidence=0.82,
                    summary=(
                        f"CSV with date column {dcol!r}"
                        + (f", series {cat_cols[0]!r}" if cat_cols else "")
                        + f", value {num_cols[-1]!r} (forecasting)"
                    ),
                    options={
                        "series": cat_cols[0] if cat_cols else None,
                        "target": num_cols[-1],
                    },
                    command_hint=command_line(*hint_argv),
                )
            )
            tab_argv = [
                "dlnet",
                "design",
                "--data",
                str(path),
                "--target",
                num_cols[-1],
                "--time",
                dcol,
            ]
            guesses.append(
                Guess(
                    importer="tabular_csv",
                    kind="tabular",
                    confidence=0.78,
                    summary=f"CSV table with time-ordered split on {dcol!r}",
                    options={"time": dcol, "target": num_cols[-1]},
                    command_hint=command_line(*tab_argv),
                )
            )
    return guesses


def _load_df(path: Path, options: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    suf = path.suffix.lower()
    if suf in EXCEL_EXTS:
        return _read_excel_df(path, options)
    if suf in PARQUET_EXTS:
        return _read_parquet_df(path, options)
    from .. import core

    try:
        return core.read_table(path), {}
    except (ValueError, OSError) as e:
        raise CliError(
            f"cannot read {path.name} as CSV: {e}", EXIT_DATA, error_id="E-CSV-UNREADABLE"
        ) from None


def _build_text_result(
    df: Any, path: Path, options: dict[str, Any], meta: dict[str, Any]
) -> ImportResult:
    import pandas as pd

    cols = [str(c) for c in df.columns]
    date_cols = set(detect_date_columns(df))
    text_col = options.get("text_col")
    if text_col is None:
        detected = detect_text_columns(df, date_cols)
        if detected:
            text_col = detected[0]
        else:
            non_num = [c for c in cols if not pd.api.types.is_numeric_dtype(df[c])]
            if not non_num:
                raise CliError(
                    f"{path.name}: no text column found; columns: {', '.join(cols)}",
                    EXIT_DATA,
                    error_id="E-DATA-UNUSABLE",
                )
            text_col = non_num[0]
    text_col = str(text_col)
    if text_col not in cols:
        raise CliError(
            f"--text-col {text_col!r} is not a column of {path.name}; columns: {', '.join(cols)}",
            error_id="E-OPTION-VALUE",
        )
    other = [c for c in cols if c != text_col]
    target_col = str(options.get("target") or (other[-1] if other else ""))
    if not target_col or target_col not in cols or target_col == text_col:
        raise CliError(
            f"{path.name}: text import needs a label column (--target); columns: {', '.join(other)}",
            error_id="E-TARGET-MISSING",
        )
    doc_col = options.get("document_col")
    if doc_col is not None and str(doc_col) not in cols:
        raise CliError(
            f"--document-col {doc_col!r} is not a column of {path.name}; columns: {', '.join(cols)}",
            error_id="E-OPTION-VALUE",
        )
    skipped: list[tuple[str, str]] = []
    valid = df[text_col].notna() & df[target_col].notna()
    n_drop = int((~valid).sum())
    if n_drop:
        skipped.append((path.name, f"{n_drop} row(s) with missing text or label dropped"))
    sub = df[valid]
    if len(sub) == 0:
        raise CliError(
            f"{path.name}: no rows with both text and label", EXIT_DATA, error_id="E-DATA-EMPTY"
        )
    texts = sub[text_col].astype(str).to_numpy(dtype=str)
    raw_y = sub[target_col]
    if pd.api.types.is_numeric_dtype(raw_y):
        y_arr: np.ndarray = raw_y.to_numpy()
        classes: dict[str, int] | None = (
            {str(k): int(c) for k, c in zip(*np.unique(y_arr, return_counts=True), strict=True)}
            if len(np.unique(y_arr)) <= 20
            else None
        )
    else:
        y_arr = raw_y.astype(str).to_numpy(dtype=str)
        classes = dict(sorted(Counter(y_arr.tolist()).items()))
    arrays: dict[str, np.ndarray] = {"text": texts, "y": y_arr}
    choices = {**meta, "text_column": text_col, "target_column": target_col}
    if doc_col is not None:
        arrays["document"] = sub[str(doc_col)].astype(str).to_numpy(dtype=str)
        choices["document_column"] = str(doc_col)
    return ImportResult(
        kind="text",
        importer="text_csv",
        output_format="npz",
        arrays=arrays,
        n_samples=len(texts),
        classes=classes,
        shape_summary=f"text ({len(texts)},) strings, y {tuple(y_arr.shape)} {y_arr.dtype}",
        value_range=None,
        skipped=skipped,
        choices=choices,
        source_files=[path],
    )


def _format_step(step: float, is_dt: bool) -> str:
    if not is_dt:
        return f"{step:g}"
    if step >= 86400 and abs(step / 86400 - round(step / 86400)) < 1e-3:
        d = round(step / 86400)
        return "1 day" if d == 1 else f"{d} days"
    if step >= 3600 and abs(step / 3600 - round(step / 3600)) < 1e-3:
        h = round(step / 3600)
        return "1 hour" if h == 1 else f"{h} hours"
    if step >= 60 and abs(step / 60 - round(step / 60)) < 1e-3:
        m = round(step / 60)
        return "1 min" if m == 1 else f"{m} min"
    return f"{step:g}s"


def _check_time_regularity(
    ts_sorted: Any,
    time_col: str,
    series_col: str | None,
    work: Any,
    choices: dict[str, Any],
    warnings_list: list[str],
) -> None:
    import pandas as pd

    if series_col is None:
        n_dup = int(ts_sorted.duplicated().sum())
        if n_dup:
            warnings_list.append(
                f"{n_dup} duplicate timestamp(s) in {time_col!r} (not merged or dropped)"
            )
    else:
        n_dup = int(work.duplicated(subset=["_dlnet_ts", series_col]).sum())
        if n_dup:
            warnings_list.append(
                f"{n_dup} duplicate ({time_col}, {series_col}) row(s) averaged per timestamp"
            )
    u_ts = ts_sorted.drop_duplicates().sort_values()
    if len(u_ts) < 2:
        return
    is_dt = bool(pd.api.types.is_datetime64_any_dtype(u_ts))
    diffs = u_ts.diff().dropna()
    pos = (
        diffs.dt.total_seconds().to_numpy(dtype=np.float64)
        if is_dt
        else diffs.to_numpy(dtype=np.float64)
    )
    usual = float(np.median(pos))
    step_label = _format_step(usual, is_dt)
    choices["usual_step"] = step_label
    gaps = pos[pos > 1.5 * usual]
    short = pos[pos < 0.5 * usual]
    if len(gaps):
        missing = int(np.sum(np.maximum(np.round(gaps / usual) - 1, 1)))
        max_gap = _format_step(float(np.max(gaps)), is_dt)
        warnings_list.append(
            f"{len(gaps)} gap(s) in {time_col!r} (usual step {step_label}, ~{missing} missing "
            f"step(s), largest gap {max_gap}; not filled)"
        )
    elif len(short):
        warnings_list.append(
            f"{len(short)} irregular step(s) shorter than usual step {step_label} in {time_col!r}"
        )


def _build_forecast_result(
    df: Any, path: Path, options: dict[str, Any], meta: dict[str, Any]
) -> ImportResult:
    import pandas as pd

    cols = [str(c) for c in df.columns]
    date_cols = detect_date_columns(df)
    asked_time = options.get("time")
    auto_sorted = False
    if asked_time is not None:
        time_col: str | None = str(asked_time)
        if time_col not in cols:
            raise CliError(
                f"--time {time_col!r} is not a column of {path.name}; columns: {', '.join(cols)}",
                error_id="E-OPTION-VALUE",
            )
    elif len(date_cols) == 1:
        time_col = date_cols[0]
        auto_sorted = True
    elif len(date_cols) > 1:
        hints = "\n".join(
            f"  - {command_line('dlnet', 'import', str(path), '--as', 'forecasting', '--time', dc)}"
            for dc in date_cols[:3]
        )
        raise CliError(
            f"{path.name} has {len(date_cols)} date columns ({', '.join(date_cols)}); choose one with --time:\n"
            + hints,
            EXIT_DATA,
            error_id="E-OPTION-VALUE",
        )
    else:
        time_col = None

    series_col = options.get("series")
    if series_col is not None:
        series_col = str(series_col)
        if series_col not in cols:
            raise CliError(
                f"--series {series_col!r} is not a column of {path.name}; columns: {', '.join(cols)}",
                error_id="E-OPTION-VALUE",
            )
    work = df.copy()
    skipped: list[tuple[str, str]] = []
    warnings_list: list[str] = []
    choices: dict[str, Any] = {**meta}
    if time_col is not None:
        date_fmt = str(options.get("date_format") or "auto")
        try:
            ts, resolved_fmt, date_note = tabular_time.parse_dates(
                work[time_col], time_col, date_format=date_fmt, strict=True
            )
        except ValueError as e:
            msg = str(e)
            if "--date-format" in msg:
                raise CliError(msg, EXIT_DATA, error_id="E-OPTION-VALUE") from None
            raise CliError(msg, EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        if date_note:
            choices["date_format"] = f"{resolved_fmt} ({date_note})"
        elif resolved_fmt not in ("mixed", "datetime", "numeric"):
            choices["date_format"] = resolved_fmt
        bad_t = int(ts.isna().sum())
        if bad_t:
            skipped.append(
                (path.name, f"{bad_t} row(s) with unparseable timestamp in {time_col!r} dropped")
            )
            work = work[ts.notna()].copy()
            ts = ts[ts.notna()]
        work["_dlnet_ts"] = ts
        work = work.sort_values("_dlnet_ts", kind="mergesort")
        choices["time_column"] = (
            f"{time_col} (auto-detected, sorted ascending)"
            if auto_sorted
            else f"{time_col} (sorted ascending)"
        )
        _check_time_regularity(
            work["_dlnet_ts"], time_col, series_col, work, choices, warnings_list
        )
    else:
        warnings_list.append(
            "no date column specified (--time): using file row order as time order"
        )

    skip_cols = {c for c in (time_col, series_col, "_dlnet_ts") if c is not None}
    asked_target = options.get("target")
    if asked_target:
        val_cols = [c.strip() for c in str(asked_target).split(",") if c.strip()]
        bad_v = [c for c in val_cols if c not in cols]
        if bad_v:
            raise CliError(
                f"--target {bad_v[0]!r} is not a column of {path.name}; columns: {', '.join(cols)}",
                error_id="E-TARGET-UNKNOWN",
            )
    else:
        val_cols = [
            c for c in cols if c not in skip_cols and pd.api.types.is_numeric_dtype(work[c])
        ]
    if not val_cols:
        raise CliError(
            f"{path.name}: no numeric value columns to forecast; pass --target <column>",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    for c in val_cols:
        work[c] = pd.to_numeric(work[c], errors="coerce")

    choices["value_columns"] = val_cols

    if series_col is not None:
        if time_col is None:
            raise CliError(
                f"--series {series_col!r} needs --time <date_column> to align the series in time",
                error_id="E-OPTION-VALUE",
            )
        piv = work.pivot_table(
            index="_dlnet_ts", columns=series_col, values=val_cols, aggfunc="mean"
        )
        piv = piv.sort_index()
        missing_cells = int(piv.isna().sum().sum())
        if missing_cells:
            piv = piv.ffill().bfill()
            warnings_list.append(
                f"{missing_cells} missing time-step cell(s) across series were forward/back-filled"
            )
        piv = piv.dropna(how="any")
        series_arr = piv.to_numpy(dtype=np.float32)
        names = [
            f"{a}:{b}"
            if isinstance(col, tuple) and len(val_cols) > 1
            else str(col[-1] if isinstance(col, tuple) else col)
            for col in piv.columns
            for a, b in [(col[0], col[1])]
            if isinstance(col, tuple)
        ]
        choices["series_column"] = series_col
        choices["n_series"] = int(series_arr.shape[1])
        arrays: dict[str, np.ndarray] = {
            "series": series_arr,
            "series_names": np.array(names, dtype=str),
        }
    else:
        sub = work[val_cols]
        n_na = int(sub.isna().any(axis=1).sum())
        if n_na:
            skipped.append((path.name, f"{n_na} row(s) with missing values dropped"))
            sub = sub.dropna()
        arr = sub.to_numpy(dtype=np.float32)
        series_arr = arr[:, 0] if arr.shape[1] == 1 else arr
        arrays = {"series": series_arr}

    if len(series_arr) < 10:
        raise CliError(
            f"{path.name}: only {len(series_arr)} time steps after cleaning; forecasting needs a longer series",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    return ImportResult(
        kind="forecasting",
        importer="forecast_csv",
        output_format="npz",
        arrays=arrays,
        n_samples=len(series_arr),
        shape_summary=f"series {tuple(series_arr.shape)} {series_arr.dtype}",
        value_range=value_range_of(series_arr),
        skipped=skipped,
        warnings=warnings_list,
        choices=choices,
        source_files=[path],
    )


def _build_tabular_result(
    df: Any, path: Path, options: dict[str, Any], meta: dict[str, Any]
) -> ImportResult:
    if df.empty:
        raise CliError(f"{path.name}: table has no rows", EXIT_DATA, error_id="E-DATA-EMPTY")
    cols = [str(c) for c in df.columns]
    date_cols = detect_date_columns(df)
    warnings_list: list[str] = []
    if date_cols and not options.get("time"):
        warnings_list.append(
            f"column {date_cols[0]!r} looks like a date/time: pass --time {date_cols[0]} for a "
            "time-ordered split, or --as forecasting for multi-step forecasting"
        )
    target = options.get("target")
    if target and str(target) not in cols:
        raise CliError(
            f"--target {target!r} is not a column of {path.name}; columns: {', '.join(cols)}",
            error_id="E-TARGET-UNKNOWN",
        )
    extra_meta: dict[str, Any] = {"columns": cols}
    if target:
        extra_meta["target"] = str(target)
    if options.get("time"):
        extra_meta["time_column"] = str(options["time"])
    return ImportResult(
        kind="tabular",
        importer="excel"
        if path.suffix.lower() in EXCEL_EXTS
        else "parquet"
        if path.suffix.lower() in PARQUET_EXTS
        else "tabular_csv",
        output_format="csv",
        csv_df=df,
        n_samples=len(df),
        shape_summary=f"{len(df)} rows x {len(cols)} columns ({', '.join(cols[:8])}{'...' if len(cols) > 8 else ''})",
        value_range=None,
        warnings=warnings_list,
        choices=meta,
        source_files=[path],
        extra_meta=extra_meta,
    )


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Read Excel, Parquet, text CSV or forecasting CSV into DLNet's native `.csv` or `.npz`."""
    df, meta = _load_df(path, options)
    as_kind = options.get("as_kind")
    if as_kind == "text" or importer_name == "text_csv":
        return _build_text_result(df, path, options, meta)
    if as_kind == "forecasting" or importer_name == "forecast_csv":
        return _build_forecast_result(df, path, options, meta)
    return _build_tabular_result(df, path, options, meta)
