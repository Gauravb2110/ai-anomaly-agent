"""Automated Email Alert Composer and SMTP / Dry-Run Dispatcher."""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
from html import escape
import os
from pathlib import Path
import smtplib
from typing import Sequence

from src.agent import AgentBrief, IncidentReport


@dataclass
class EmailDispatchResult:
    """Outcome of generating and optionally sending an anomaly alert email."""

    sent: bool
    mode: str  # "DRY_RUN" | "SMTP_SENT" | "SKIPPED_NO_ALERT"
    subject: str
    recipients: list[str]
    html_preview_path: str | None
    text_preview_path: str | None
    html_body: str
    text_body: str
    message: str


def _severity_color(severity: str) -> str:
    return {
        "CRITICAL": "#DC2626",
        "MEDIUM": "#D97706",
        "LOW": "#2563EB",
    }.get(severity.upper(), "#4B5563")


def render_alert_email(
    brief: AgentBrief,
    source_name: str,
    target_incidents: Sequence[IncidentReport] | None = None,
) -> tuple[str, str, str]:
    """Render (subject, plain_text_body, html_body) for an anomaly alert."""
    incidents = list(target_incidents if target_incidents is not None else brief.incidents[:5])
    top_sev = incidents[0].severity if incidents else "INFO"
    subject = f"[{top_sev}] AI Anomaly Agent Alert — {brief.headline}"

    # Plain-text version
    text_lines = [
        f"AI ANOMALY AGENT ALERT ({brief.overall_status})",
        f"Source: {source_name}",
        f"Engine: {brief.provider_used}",
        "",
        "EXECUTIVE SUMMARY:",
        brief.executive_summary,
        "",
    ]
    for inc in incidents:
        text_lines.append(f"=== {inc.date} | {inc.severity} | {inc.title} ===")
        text_lines.append(f"Root Cause: {inc.root_cause_hypothesis}")
        text_lines.append(f"Impact: {inc.business_impact}")
        text_lines.append("Recommended Actions:")
        for act in inc.recommended_actions:
            text_lines.append(f"  - {act}")
        text_lines.append("")
    text_body = "\n".join(text_lines)

    # HTML version
    incident_blocks = []
    for inc in incidents:
        badge_bg = _severity_color(inc.severity)
        rows_html = "".join(
            f"""
            <tr>
              <td style="padding:8px 10px;border-bottom:1px solid #E5E7EB;font-family:monospace;">{escape(e.metric)}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #E5E7EB;text-align:right;">{e.actual_value:,.2f}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #E5E7EB;text-align:right;">{e.expected_value:,.2f}</td>
              <td style="padding:8px 10px;border-bottom:1px solid #E5E7EB;text-align:right;font-weight:600;color:{'#DC2626' if e.direction == 'DROP' else '#B45309'};">{e.pct_change:+.1f}%</td>
              <td style="padding:8px 10px;border-bottom:1px solid #E5E7EB;text-align:right;">{e.seasonal_z_score:+.2f}</td>
            </tr>
            """
            for e in inc.events
        )
        actions_html = "".join(f"<li style='margin-bottom:4px;'>{escape(a)}</li>" for a in inc.recommended_actions)
        incident_blocks.append(
            f"""
            <div style="margin-top:20px;border:1px solid #E5E7EB;border-radius:10px;overflow:hidden;background:#FFFFFF;">
              <div style="padding:14px 18px;background:#F9FAFB;border-bottom:1px solid #E5E7EB;">
                <span style="display:inline-block;padding:3px 9px;border-radius:999px;background:{badge_bg};color:#FFFFFF;font-size:11px;font-weight:700;letter-spacing:0.5px;">{escape(inc.severity)}</span>
                <span style="margin-left:8px;font-size:13px;color:#6B7280;font-weight:600;">{escape(inc.date)}</span>
                <h3 style="margin:8px 0 0 0;font-size:16px;color:#111827;">{escape(inc.title)}</h3>
              </div>
              <div style="padding:16px 18px;">
                <p style="margin:0 0 8px 0;font-size:14px;color:#1F2937;"><strong>Root-Cause Hypothesis:</strong> {escape(inc.root_cause_hypothesis)}</p>
                <p style="margin:0 0 14px 0;font-size:14px;color:#1F2937;"><strong>Business Impact:</strong> {escape(inc.business_impact)}</p>
                <table style="width:100%;border-collapse:collapse;font-size:13px;margin-bottom:14px;">
                  <thead>
                    <tr style="background:#F3F4F6;color:#374151;text-align:left;">
                      <th style="padding:8px 10px;">Metric</th>
                      <th style="padding:8px 10px;text-align:right;">Actual</th>
                      <th style="padding:8px 10px;text-align:right;">Expected</th>
                      <th style="padding:8px 10px;text-align:right;">Delta</th>
                      <th style="padding:8px 10px;text-align:right;">Seasonal Z</th>
                    </tr>
                  </thead>
                  <tbody>{rows_html}</tbody>
                </table>
                <div style="font-size:13px;color:#374151;">
                  <strong>Recommended Next Steps:</strong>
                  <ul style="margin:6px 0 0 18px;padding:0;">{actions_html}</ul>
                </div>
              </div>
            </div>
            """
        )

    html_body = f"""<!DOCTYPE html>
<html>
<body style="margin:0;padding:24px;background:#F3F4F6;font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;color:#111827;">
  <div style="max-width:720px;margin:0 auto;background:#FFFFFF;border-radius:12px;padding:24px;border:1px solid #E5E7EB;">
    <div style="border-bottom:2px solid #111827;padding-bottom:14px;margin-bottom:16px;">
      <div style="font-size:12px;text-transform:uppercase;letter-spacing:1px;color:#6B7280;font-weight:700;">AI Anomaly Agent • Automated KPI Alert</div>
      <h1 style="margin:6px 0 4px 0;font-size:20px;color:#111827;">{escape(brief.headline)}</h1>
      <div style="font-size:12px;color:#6B7280;">Dataset: {escape(source_name)} &nbsp;|&nbsp; Engine: {escape(brief.provider_used)}</div>
    </div>
    <div style="padding:14px 16px;background:#EFF6FF;border-left:4px solid #2563EB;border-radius:6px;font-size:14px;line-height:1.5;color:#1E3A8A;">
      <strong>Executive Summary:</strong> {escape(brief.executive_summary)}
    </div>
    {''.join(incident_blocks)}
  </div>
</body>
</html>"""

    return subject, text_body, html_body


def dispatch_alert_email(
    brief: AgentBrief,
    source_name: str,
    recipients: list[str] | None = None,
    dry_run: bool = True,
    output_dir: str | Path = "reports",
    smtp_host: str | None = None,
    smtp_port: int | None = None,
    smtp_user: str | None = None,
    smtp_password: str | None = None,
    only_latest: bool = False,
    latest_date: str | None = None,
) -> EmailDispatchResult:
    """Save HTML/text email previews and optionally send via SMTP when anomalies exist."""
    target_incidents = brief.incidents
    if only_latest and latest_date:
        target_incidents = [inc for inc in brief.incidents if inc.date == latest_date]

    to_list = recipients or [
        r.strip() for r in os.getenv("ALERT_RECIPIENTS", "stakeholder@example.com").split(",") if r.strip()
    ]

    if not target_incidents:
        return EmailDispatchResult(
            sent=False,
            mode="SKIPPED_NO_ALERT",
            subject="No anomalies to alert",
            recipients=to_list,
            html_preview_path=None,
            text_preview_path=None,
            html_body="",
            text_body="",
            message="No anomalies matched the alert criteria; email dispatch skipped.",
        )

    subject, text_body, html_body = render_alert_email(brief, source_name, target_incidents[:5])

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    html_file = out_path / "latest_alert_email.html"
    text_file = out_path / "latest_alert_email.txt"
    html_file.write_text(html_body, encoding="utf-8")
    text_file.write_text(text_body, encoding="utf-8")

    host = smtp_host or os.getenv("SMTP_HOST", "")
    port = smtp_port or int(os.getenv("SMTP_PORT", "587"))
    user = smtp_user or os.getenv("SMTP_USER", "")
    password = smtp_password or os.getenv("SMTP_PASSWORD", "")

    if dry_run or not (host and user and password):
        reason = "Dry-run mode enabled" if dry_run else "SMTP credentials not configured (fell back to dry-run)"
        return EmailDispatchResult(
            sent=False,
            mode="DRY_RUN",
            subject=subject,
            recipients=to_list,
            html_preview_path=str(html_file),
            text_preview_path=str(text_file),
            html_body=html_body,
            text_body=text_body,
            message=f"{reason}. Saved email preview to {html_file}.",
        )

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = user
    msg["To"] = ", ".join(to_list)
    msg.set_content(text_body)
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(host, port, timeout=20) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)

    return EmailDispatchResult(
        sent=True,
        mode="SMTP_SENT",
        subject=subject,
        recipients=to_list,
        html_preview_path=str(html_file),
        text_preview_path=str(text_file),
        html_body=html_body,
        text_body=text_body,
        message=f"Alert email sent via {host} to {', '.join(to_list)}.",
    )
