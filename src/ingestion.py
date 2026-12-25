"""Spreadsheet ingestion, date parsing, and data-quality validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO
import pandas as pd


DATE_COLUMN_CANDIDATES = ("date", "timestamp", "ds", "day", "period", "created_at")


@dataclass
class DataQualityReport:
    """Summary of spreadsheet health checks performed during ingestion."""

    source_name: str
    sheet_name: str | None
    row_count: int
    date_start: str
    date_end: str
    metric_columns: list[str]
    missing_cells_filled: int
    duplicate_dates_merged: int
    date_gaps_detected: int


def list_excel_sheets(source: str | Path | BinaryIO) -> list[str]:
    """Return available sheet names for an Excel workbook."""
    excel = pd.ExcelFile(source, engine="openpyxl")
    return [str(s) for s in excel.sheet_names]


def detect_date_column(df: pd.DataFrame) -> str:
    """Identify the primary date column by name or parseability."""
    lower_map = {str(col).strip().lower(): str(col) for col in df.columns}
    for candidate in DATE_COLUMN_CANDIDATES:
        if candidate in lower_map:
            return lower_map[candidate]

    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return str(col)
        if df[col].dtype == object:
            parsed = pd.to_datetime(df[col], errors="coerce")
            if parsed.notna().mean() >= 0.85:
                return str(col)

    raise ValueError(
        "Could not detect a date column. Ensure the sheet includes a 'date' or 'timestamp' column."
    )


def load_kpi_dataframe(
    source: str | Path | BinaryIO,
    sheet_name: str | None = None,
    date_col: str | None = None,
    source_label: str | None = None,
) -> tuple[pd.DataFrame, str, list[str], DataQualityReport]:
    """Load an Excel or CSV KPI dataset, normalize dates, and validate numeric metrics.

    Returns:
        Tuple of (clean_df, resolved_date_col, metric_columns, quality_report).
    """
    label = source_label or (Path(source).name if isinstance(source, (str, Path)) else "uploaded_file")
    is_csv = label.lower().endswith(".csv")

    resolved_sheet: str | None = None
    if is_csv:
        raw_df = pd.read_csv(source)
    else:
        sheets = list_excel_sheets(source)
        if not sheets:
            raise ValueError("The Excel workbook contains no sheets.")
        resolved_sheet = sheet_name if (sheet_name and sheet_name in sheets) else sheets[0]
        if hasattr(source, "seek"):
            source.seek(0)
        raw_df = pd.read_excel(source, sheet_name=resolved_sheet, engine="openpyxl")

    if raw_df.empty:
        raise ValueError("The selected dataset is empty.")

    raw_df = raw_df.copy()
    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    resolved_date_col = date_col if (date_col and date_col in raw_df.columns) else detect_date_column(raw_df)

    raw_df[resolved_date_col] = pd.to_datetime(raw_df[resolved_date_col], errors="coerce")
    raw_df = raw_df.dropna(subset=[resolved_date_col]).sort_values(resolved_date_col)
    if raw_df.empty:
        raise ValueError(f"Column '{resolved_date_col}' contained no valid dates.")

    # Coerce numeric columns (exclude date column and non-numeric label columns)
    metric_columns: list[str] = []
    for col in raw_df.columns:
        if col == resolved_date_col:
            continue
        if pd.api.types.is_numeric_dtype(raw_df[col]):
            metric_columns.append(col)
        else:
            coerced = pd.to_numeric(
                raw_df[col].astype(str).str.replace(",", "", regex=False).str.replace("$", "", regex=False),
                errors="coerce",
            )
            if coerced.notna().mean() >= 0.85:
                raw_df[col] = coerced
                metric_columns.append(col)

    if not metric_columns:
        raise ValueError("No numeric KPI metric columns were found in the dataset.")

    duplicate_count = int(raw_df[resolved_date_col].duplicated().sum())
    if duplicate_count > 0:
        raw_df = raw_df.groupby(resolved_date_col, as_index=False)[metric_columns].mean()
    else:
        raw_df = raw_df[[resolved_date_col, *metric_columns]].reset_index(drop=True)

    missing_before = int(raw_df[metric_columns].isna().sum().sum())
    if missing_before > 0:
        raw_df[metric_columns] = raw_df[metric_columns].interpolate(method="linear", limit_direction="both")

    # Count gaps larger than 1 day (informational for daily series)
    diffs = raw_df[resolved_date_col].diff().dt.days.dropna()
    date_gaps = int((diffs > 1).sum())

    report = DataQualityReport(
        source_name=label,
        sheet_name=resolved_sheet,
        row_count=len(raw_df),
        date_start=str(raw_df[resolved_date_col].min().date()),
        date_end=str(raw_df[resolved_date_col].max().date()),
        metric_columns=metric_columns,
        missing_cells_filled=missing_before,
        duplicate_dates_merged=duplicate_count,
        date_gaps_detected=date_gaps,
    )
    return raw_df, resolved_date_col, metric_columns, report
