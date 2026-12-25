"""AI Business-Context & Root-Cause Agent (100% Free Local Analyst + Optional Ollama / Gemini Free Tier)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
import os
import urllib.error
import urllib.request
import numpy as np
import pandas as pd

from src.detector import AnomalyEvent, DetectionResult


@dataclass
class IncidentReport:
    """Grouped anomaly incident on a specific date with root-cause diagnosis."""

    date: str
    severity: str
    title: str
    metrics_affected: list[str]
    root_cause_hypothesis: str
    business_impact: str
    recommended_actions: list[str]
    events: list[AnomalyEvent]


@dataclass
class AgentBrief:
    """Executive brief produced by the AI Anomaly Agent."""

    overall_status: str
    headline: str
    executive_summary: str
    estimated_total_revenue_impact_usd: float | None
    incidents: list[IncidentReport]
    top_correlations: list[dict[str, float | str]]
    provider_used: str

    def to_dict(self) -> dict:
        return {
            "overall_status": self.overall_status,
            "headline": self.headline,
            "executive_summary": self.executive_summary,
            "estimated_total_revenue_impact_usd": self.estimated_total_revenue_impact_usd,
            "provider_used": self.provider_used,
            "top_correlations": self.top_correlations,
            "incidents": [
                {
                    "date": inc.date,
                    "severity": inc.severity,
                    "title": inc.title,
                    "metrics_affected": inc.metrics_affected,
                    "root_cause_hypothesis": inc.root_cause_hypothesis,
                    "business_impact": inc.business_impact,
                    "recommended_actions": inc.recommended_actions,
                    "events": [e.to_dict() for e in inc.events],
                }
                for inc in self.incidents
            ],
        }


def _compute_top_correlations(df: pd.DataFrame, metric_cols: list[str], limit: int = 8) -> list[dict[str, float | str]]:
    """Extract strongest pairwise Pearson correlations across KPIs."""
    if len(metric_cols) < 2 or len(df) < 5:
        return []
    corr = df[metric_cols].corr().fillna(0.0)
    pairs: list[dict[str, float | str]] = []
    for i in range(len(metric_cols)):
        for j in range(i + 1, len(metric_cols)):
            m1, m2 = metric_cols[i], metric_cols[j]
            val = float(corr.loc[m1, m2])
            pairs.append({"metric_a": m1, "metric_b": m2, "correlation": round(val, 3)})
    pairs.sort(key=lambda x: abs(float(x["correlation"])), reverse=True)
    return pairs[:limit]


def _find_metric(events_by_metric: dict[str, AnomalyEvent], keywords: tuple[str, ...]) -> AnomalyEvent | None:
    for name, ev in events_by_metric.items():
        low = name.lower()
        if any(k in low for k in keywords):
            return ev
    return None


def _diagnose_incident(date_str: str, day_events: list[AnomalyEvent]) -> IncidentReport:
    """Apply KPI causal-chain heuristics & funnel decomposition to diagnose root cause."""
    by_metric = {e.metric: e for e in day_events}
    sev_order = {"CRITICAL": 0, "MEDIUM": 1, "LOW": 2}
    top_sev = min((e.severity for e in day_events), key=lambda s: sev_order.get(s, 3))

    rev_ev = _find_metric(by_metric, ("revenue", "gmv", "sales", "mrr", "arr"))
    sess_ev = _find_metric(by_metric, ("session", "traffic", "visit", "users"))
    conv_ev = _find_metric(by_metric, ("conversion", "cvr"))
    aov_ev = _find_metric(by_metric, ("aov", "avg_order", "order_value", "arpu"))
    err_ev = _find_metric(by_metric, ("error", "fail", "latency", "crash"))
    bounce_ev = _find_metric(by_metric, ("bounce",))
    refund_ev = _find_metric(by_metric, ("refund", "churn", "cancel"))
    ticket_ev = _find_metric(by_metric, ("ticket", "complaint", "support"))
    cac_ev = _find_metric(by_metric, ("cac", "cpa", "cpc"))

    # Pattern 1: Technical / Checkout Outage
    if err_ev and err_ev.direction == "SPIKE" and (conv_ev and conv_ev.direction == "DROP" or rev_ev and rev_ev.direction == "DROP"):
        title = "Checkout / Technical Failure Impacting Revenue"
        parts = [
            f"`{err_ev.metric}` surged {err_ev.pct_change:+.1f}% ({err_ev.actual_value} vs expected {err_ev.expected_value})."
        ]
        if conv_ev:
            parts.append(
                f"This directly choked funnel completion: `{conv_ev.metric}` dropped {conv_ev.pct_change:+.1f}%."
            )
        if ticket_ev and ticket_ev.direction == "SPIKE":
            parts.append(
                f"Customer friction is confirmed by a {ticket_ev.pct_change:+.1f}% jump in `{ticket_ev.metric}`."
            )
        hypothesis = " ".join(parts)
        actions = [
            "Page on-call Payments / Checkout Engineering immediately to inspect 5xx/gateway logs.",
            "Verify recent deploys, payment provider webhooks, and mobile vs desktop error split.",
            "Enable fallback payment processor or rollback latest checkout release if error rate remains >2%.",
        ]
    # Pattern 2: Traffic Quality / Bot Surge
    elif sess_ev and sess_ev.direction == "SPIKE" and ((bounce_ev and bounce_ev.direction == "SPIKE") or (conv_ev and conv_ev.direction == "DROP")):
        title = "Low-Quality / Bot Traffic Surge Diluting Conversion"
        hypothesis = (
            f"`{sess_ev.metric}` spiked {sess_ev.pct_change:+.1f}%, while "
            + (f"`{bounce_ev.metric}` jumped {bounce_ev.pct_change:+.1f}% " if bounce_ev else "")
            + (f"and `{conv_ev.metric}` fell {conv_ev.pct_change:+.1f}%." if conv_ev else "without proportional order growth.")
            + (f" `{cac_ev.metric}` also worsened ({cac_ev.pct_change:+.1f}%)." if cac_ev and cac_ev.direction == "SPIKE" else "")
            + " Indicates paid campaign mis-targeting, spam traffic, or an unattributed referral spike."
        )
        actions = [
            "Break down sessions by UTM source/medium and geo to isolate the spike source.",
            "Check WAF / bot-filtering rules and pause any underperforming paid ad sets immediately.",
            "Exclude bot traffic from executive conversion reporting so baseline KPIs stay clean.",
        ]
    # Pattern 3: Pricing / AOV Anomaly or Refund / Churn Spike
    elif aov_ev and aov_ev.direction == "SPIKE":
        title = "Abnormal Order Value Spike (Promo / Pricing / Whale Event)"
        hypothesis = (
            f"`{aov_ev.metric}` jumped {aov_ev.pct_change:+.1f}% ({aov_ev.actual_value} vs {aov_ev.expected_value}). "
            "Could reflect a bulk enterprise order, SKU pricing misconfiguration, or promo stacking."
        )
        actions = [
            "Audit top 20 orders from this date for abnormal SKU quantities or discount codes.",
            "Monitor refund/chargeback rates over the next 48-72 hours for delayed fallout.",
        ]
    elif refund_ev and refund_ev.direction == "SPIKE":
        title = "Elevated Refund / Churn Spike"
        hypothesis = (
            f"`{refund_ev.metric}` spiked {refund_ev.pct_change:+.1f}% ({refund_ev.actual_value} vs {refund_ev.expected_value}), "
            "signaling fulfillment delays, defective batch/feature regression, or delayed fallout from prior orders."
        )
        actions = [
            "Inspect top refund reason codes and correlate with order cohorts from 2-5 days prior.",
            "Review carrier SLAs and product quality tickets with Customer Success.",
        ]
    else:
        # Generic multi-metric or single-metric diagnosis
        lead = max(day_events, key=lambda e: abs(e.seasonal_z_score))
        title = f"Unusual {lead.direction.title()} in {lead.metric}"
        summary_bits = [
            f"`{e.metric}` showed a {e.direction} of {e.pct_change:+.1f}% (actual {e.actual_value} vs expected {e.expected_value}, Z={e.seasonal_z_score:+.2f})"
            for e in day_events[:4]
        ]
        hypothesis = "Statistical deviation detected across: " + "; ".join(summary_bits) + "."
        actions = [
            f"Slice `{lead.metric}` by segment (channel, region, device) to isolate the driver.",
            "Cross-check data pipeline freshness and upstream tracking events for reporting artifacts.",
        ]

    # Compute Business Impact summary
    if rev_ev:
        delta = rev_ev.actual_value - rev_ev.expected_value
        impact = (
            f"Estimated `{rev_ev.metric}` variance: ${delta:+,.2f} ({rev_ev.pct_change:+.1f}% vs expected ${rev_ev.expected_value:,.2f})."
        )
    else:
        lead = max(day_events, key=lambda e: abs(e.pct_change))
        impact = (
            f"Primary KPI shift on `{lead.metric}`: {lead.pct_change:+.1f}% "
            f"(actual {lead.actual_value:,.2f} vs expected {lead.expected_value:,.2f})."
        )

    return IncidentReport(
        date=date_str,
        severity=top_sev,
        title=title,
        metrics_affected=[e.metric for e in day_events],
        root_cause_hypothesis=hypothesis,
        business_impact=impact,
        recommended_actions=actions,
        events=day_events,
    )


def _call_ollama_summary(prompt: str, model: str, base_url: str) -> str | None:
    """Optional free local LLM enhancement via Ollama REST API."""
    url = f"{base_url.rstrip('/')}/api/generate"
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            text = str(data.get("response", "")).strip()
            return text or None
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


def _call_gemini_free_summary(prompt: str, api_key: str) -> str | None:
    """Optional Google Gemini free-tier REST API call (no extra SDK required)."""
    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={api_key}"
    )
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 350},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            candidates = data.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                if parts:
                    return str(parts[0].get("text", "")).strip() or None
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None
    return None


def generate_agent_brief(
    df: pd.DataFrame,
    metric_cols: list[str],
    detection: DetectionResult,
    provider_preference: str = "auto",
) -> AgentBrief:
    """Group detected anomalies into incidents and generate business-context executive brief."""
    grouped: dict[str, list[AnomalyEvent]] = defaultdict(list)
    for ev in detection.events:
        grouped[ev.date].append(ev)

    incidents: list[IncidentReport] = []
    for date_str in sorted(grouped.keys(), reverse=True):
        incidents.append(_diagnose_incident(date_str, grouped[date_str]))

    # Calculate total revenue variance across revenue anomaly events if revenue column exists
    rev_deltas = [
        ev.actual_value - ev.expected_value
        for ev in detection.events
        if any(k in ev.metric.lower() for k in ("revenue", "gmv", "sales", "mrr", "arr"))
    ]
    total_rev_impact = round(sum(rev_deltas), 2) if rev_deltas else None

    top_corrs = _compute_top_correlations(df, metric_cols)

    if not incidents:
        return AgentBrief(
            overall_status="HEALTHY",
            headline=f"All {len(metric_cols)} KPIs are within expected bounds as of {detection.latest_date}.",
            executive_summary=(
                f"Analyzed {len(df)} days across {len(metric_cols)} metrics. No statistically significant anomalies "
                "exceeded the rolling MAD or weekday-adjusted thresholds."
            ),
            estimated_total_revenue_impact_usd=0.0 if total_rev_impact is not None else None,
            incidents=[],
            top_correlations=top_corrs,
            provider_used="Free Statistical Root-Cause Agent (Offline)",
        )

    active_latest = [inc for inc in incidents if inc.date == detection.latest_date]
    has_critical = any(inc.severity == "CRITICAL" for inc in (active_latest or incidents))
    overall_status = "CRITICAL_ALERT" if active_latest and has_critical else ("WARNING" if active_latest else "HISTORICAL_INCIDENTS")

    lead_inc = active_latest[0] if active_latest else incidents[0]
    if active_latest:
        headline = f"[{lead_inc.severity}] Active Anomaly on {lead_inc.date}: {lead_inc.title}"
    else:
        headline = f"Latest day ({detection.latest_date}) is healthy; {len(incidents)} historical incident(s) detected."

    rev_note = (
        f" Net anomalous revenue variance across detected incidents is ${total_rev_impact:+,.2f}."
        if total_rev_impact is not None
        else ""
    )
    default_summary = (
        f"Detected {len(detection.events)} anomalous KPI reading(s) grouped into {len(incidents)} incident date(s) "
        f"through {detection.latest_date}. Top priority ({lead_inc.date}): {lead_inc.root_cause_hypothesis}{rev_note}"
    )

    provider_used = "Free Statistical Root-Cause Agent (Offline)"
    executive_summary = default_summary

    # Optional zero-cost LLM narrative polish if user enabled Ollama or Gemini free tier
    pref = provider_preference.lower().strip()
    ollama_model = os.getenv("OLLAMA_MODEL", "").strip()
    ollama_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()

    if pref in ("auto", "ollama", "gemini") and (ollama_model or gemini_key):
        evidence_lines = [
            f"- {inc.date} [{inc.severity}] {inc.title}: {inc.root_cause_hypothesis} ({inc.business_impact})"
            for inc in incidents[:4]
        ]
        prompt = (
            "You are a senior Data Science Business Analyst writing a concise 3-sentence executive alert "
            "for leadership based ONLY on these verified anomaly findings:\n"
            + "\n".join(evidence_lines)
            + f"\nLatest date: {detection.latest_date}. Do not invent numbers."
        )
        if pref in ("auto", "ollama") and ollama_model:
            llm_text = _call_ollama_summary(prompt, ollama_model, ollama_url)
            if llm_text:
                executive_summary = llm_text
                provider_used = f"Ollama Local LLM ({ollama_model}) + Statistical Agent"
        elif pref in ("auto", "gemini") and gemini_key:
            llm_text = _call_gemini_free_summary(prompt, gemini_key)
            if llm_text:
                executive_summary = llm_text
                provider_used = "Google Gemini Free Tier + Statistical Agent"

    return AgentBrief(
        overall_status=overall_status,
        headline=headline,
        executive_summary=executive_summary,
        estimated_total_revenue_impact_usd=total_rev_impact,
        incidents=incidents,
        top_correlations=top_corrs,
        provider_used=provider_used,
    )
