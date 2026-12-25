"""CLI runner for the AI Anomaly Agent pipeline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from src.agent import generate_agent_brief
from src.data_generator import save_sample_excel
from src.detector import detect_anomalies
from src.emailer import dispatch_alert_email
from src.ingestion import load_kpi_dataframe


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    """Load simple KEY=VALUE pairs from .env without requiring external dependencies."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip('"').strip("'"))


def run_pipeline(
    input_path: Path,
    sheet_name: str | None = None,
    window: int = 14,
    z_threshold: float = 3.0,
    use_isolation_forest: bool = True,
    provider: str = "auto",
    dry_run: bool = True,
    only_latest: bool = False,
    output_dir: Path = Path("reports"),
    recipients: list[str] | None = None,
) -> dict:
    """Execute ingestion, anomaly detection, AI root-cause analysis, and email alerting."""
    if not input_path.exists() and input_path.as_posix().endswith("ecommerce_kpis.xlsx"):
        save_sample_excel(input_path)

    df, date_col, metric_cols, dq_report = load_kpi_dataframe(input_path, sheet_name=sheet_name)
    detection = detect_anomalies(
        df=df,
        date_col=date_col,
        metric_cols=metric_cols,
        window=window,
        z_threshold=z_threshold,
        use_isolation_forest=use_isolation_forest,
    )
    brief = generate_agent_brief(
        df=df,
        metric_cols=metric_cols,
        detection=detection,
        provider_preference=provider,
    )
    email_res = dispatch_alert_email(
        brief=brief,
        source_name=dq_report.source_name,
        recipients=recipients,
        dry_run=dry_run,
        output_dir=output_dir,
        only_latest=only_latest,
        latest_date=detection.latest_date,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    report_payload = {
        "data_quality": {
            "source_name": dq_report.source_name,
            "sheet_name": dq_report.sheet_name,
            "row_count": dq_report.row_count,
            "date_start": dq_report.date_start,
            "date_end": dq_report.date_end,
            "metric_columns": dq_report.metric_columns,
            "missing_cells_filled": dq_report.missing_cells_filled,
            "duplicate_dates_merged": dq_report.duplicate_dates_merged,
            "date_gaps_detected": dq_report.date_gaps_detected,
        },
        "detection_summary": {
            "latest_date": detection.latest_date,
            "total_events": len(detection.events),
            "active_latest_events": len(detection.active_latest_events),
            "multivariate_outlier_dates": detection.multivariate_dates,
        },
        "agent_brief": brief.to_dict(),
        "email_dispatch": {
            "sent": email_res.sent,
            "mode": email_res.mode,
            "subject": email_res.subject,
            "recipients": email_res.recipients,
            "html_preview_path": email_res.html_preview_path,
            "text_preview_path": email_res.text_preview_path,
            "message": email_res.message,
        },
    }
    json_path = output_dir / "latest_report.json"
    json_path.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
    return report_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Anomaly Agent — Automated Excel KPI Monitoring & Alerting")
    parser.add_argument("--input", type=Path, default=Path("data/ecommerce_kpis.xlsx"), help="Path to .xlsx or .csv KPI file")
    parser.add_argument("--sheet", type=str, default="Daily_KPIs", help="Excel sheet name (ignored for CSV)")
    parser.add_argument("--window", type=int, default=14, help="Rolling baseline window in days")
    parser.add_argument("--z-threshold", type=float, default=3.0, help="Modified/Seasonal Z-score threshold")
    parser.add_argument("--no-iforest", action="store_true", help="Disable multivariate Isolation Forest")
    parser.add_argument("--provider", choices=["auto", "offline", "ollama", "gemini"], default="auto", help="AI summary provider")
    parser.add_argument("--send-email", action="store_true", help="Attempt live SMTP email delivery (otherwise dry-run preview)")
    parser.add_argument("--only-latest", action="store_true", help="Alert only if latest date has anomalies")
    parser.add_argument("--recipients", type=str, default="", help="Comma-separated recipient email addresses")
    parser.add_argument("--output-dir", type=Path, default=Path("reports"), help="Directory for JSON/HTML outputs")
    return parser


def main() -> None:
    _load_dotenv()
    args = build_parser().parse_args()
    recipients = [r.strip() for r in args.recipients.split(",") if r.strip()] or None

    result = run_pipeline(
        input_path=args.input,
        sheet_name=args.sheet,
        window=args.window,
        z_threshold=args.z_threshold,
        use_isolation_forest=not args.no_iforest,
        provider=args.provider,
        dry_run=not args.send_email,
        only_latest=args.only_latest,
        output_dir=args.output_dir,
        recipients=recipients,
    )

    brief = result["agent_brief"]
    det = result["detection_summary"]
    email = result["email_dispatch"]
    print(f"\n=== AI ANOMALY AGENT ({brief['overall_status']}) ===")
    print(f"Headline : {brief['headline']}")
    print(f"Dataset  : {result['data_quality']['source_name']} ({result['data_quality']['row_count']} rows, up to {det['latest_date']})")
    print(f"Events   : {det['total_events']} total | {det['active_latest_events']} on latest date")
    print(f"Engine   : {brief['provider_used']}")
    print(f"Summary  : {brief['executive_summary']}")
    print(f"Email    : [{email['mode']}] {email['message']}\n")


if __name__ == "__main__":
    main()
