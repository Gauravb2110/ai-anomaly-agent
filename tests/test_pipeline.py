"""End-to-end tests for the AI Anomaly Agent pipeline."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from main import run_pipeline
from src.agent import generate_agent_brief
from src.data_generator import save_sample_excel
from src.detector import detect_anomalies
from src.emailer import dispatch_alert_email
from src.ingestion import load_kpi_dataframe


def test_sample_excel_and_ingestion(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    save_sample_excel(xlsx)
    assert xlsx.exists()

    df, date_col, metric_cols, dq = load_kpi_dataframe(xlsx, sheet_name="Daily_KPIs")
    assert date_col == "date"
    assert len(df) == 120
    assert "daily_revenue_usd" in metric_cols
    assert "checkout_error_rate_pct" in metric_cols
    assert dq.row_count == 120


def test_anomaly_detection_catches_injected_outage(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    save_sample_excel(xlsx)
    df, date_col, metric_cols, _ = load_kpi_dataframe(xlsx, sheet_name="Daily_KPIs")

    result = detect_anomalies(df, date_col, metric_cols, window=14, z_threshold=3.0)
    assert len(result.events) > 0
    assert len(result.active_latest_events) >= 2

    latest_metrics = {e.metric for e in result.active_latest_events}
    assert "checkout_error_rate_pct" in latest_metrics
    assert "conversion_rate_pct" in latest_metrics or "daily_revenue_usd" in latest_metrics


def test_free_agent_root_cause_diagnosis(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    save_sample_excel(xlsx)
    df, date_col, metric_cols, _ = load_kpi_dataframe(xlsx, sheet_name="Daily_KPIs")

    detection = detect_anomalies(df, date_col, metric_cols)
    brief = generate_agent_brief(df, metric_cols, detection, provider_preference="offline")

    assert brief.overall_status == "CRITICAL_ALERT"
    assert brief.estimated_total_revenue_impact_usd is not None
    assert brief.estimated_total_revenue_impact_usd < 0
    assert len(brief.incidents) >= 3
    assert len(brief.incidents) <= 10  # High precision: no noisy false-positive spam
    assert "Checkout" in brief.incidents[0].title or "Technical" in brief.incidents[0].title


def test_csv_ingestion_with_missing_values_and_duplicates(tmp_path: Path) -> None:
    csv_path = tmp_path / "custom.csv"
    raw = pd.DataFrame({
        "timestamp": ["2026-01-01", "2026-01-02", "2026-01-02", "2026-01-03", "2026-01-04"],
        "revenue": [100.0, 105.0, 115.0, None, 112.0],
        "signups": [10, 11, 13, 12, 11],
    })
    raw.to_csv(csv_path, index=False)

    df, date_col, metric_cols, dq = load_kpi_dataframe(csv_path)
    assert date_col == "timestamp"
    assert len(df) == 4
    assert dq.duplicate_dates_merged == 1
    assert dq.missing_cells_filled == 1
    assert set(metric_cols) == {"revenue", "signups"}


def test_email_dry_run_and_full_cli_pipeline(tmp_path: Path) -> None:
    xlsx = tmp_path / "sample.xlsx"
    reports_dir = tmp_path / "reports"
    save_sample_excel(xlsx)

    payload = run_pipeline(
        input_path=xlsx,
        sheet_name="Daily_KPIs",
        provider="offline",
        dry_run=True,
        output_dir=reports_dir,
    )

    assert payload["agent_brief"]["overall_status"] == "CRITICAL_ALERT"
    assert payload["email_dispatch"]["mode"] == "DRY_RUN"
    assert (reports_dir / "latest_report.json").exists()
    assert (reports_dir / "latest_alert_email.html").exists()
    assert (reports_dir / "latest_alert_email.txt").exists()


def test_dispatch_skips_when_no_anomalies(tmp_path: Path) -> None:
    dates = pd.date_range("2026-01-01", periods=30, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "revenue": [1000.0 + (i % 2) for i in range(30)],
        "orders": [50 + (i % 2) for i in range(30)],
    })
    detection = detect_anomalies(df, "date", ["revenue", "orders"], z_threshold=4.5, use_isolation_forest=False)
    brief = generate_agent_brief(df, ["revenue", "orders"], detection, provider_preference="offline")
    res = dispatch_alert_email(brief, "flat.csv", dry_run=True, output_dir=tmp_path)
    assert res.mode == "SKIPPED_NO_ALERT"
    assert not res.sent
