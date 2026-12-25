"""Streamlit Interactive Dashboard for the AI Anomaly Agent — Dynamic & Plain-English Edition."""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.agent import IncidentReport, generate_agent_brief
from src.data_generator import save_sample_excel
from src.detector import DetectionResult, detect_anomalies
from src.emailer import dispatch_alert_email
from src.ingestion import list_excel_sheets, load_kpi_dataframe


SAMPLE_XLSX = Path("data/ecommerce_kpis.xlsx")

METRIC_LABELS = {
    "daily_revenue_usd": "Daily Revenue ($)",
    "sessions": "Website Visits (Sessions)",
    "orders": "Total Orders",
    "conversion_rate_pct": "Conversion Rate (%)",
    "avg_order_value_usd": "Average Order Value ($)",
    "checkout_error_rate_pct": "Checkout Error Rate (%)",
    "bounce_rate_pct": "Bounce Rate (%)",
    "refund_rate_pct": "Refund Rate (%)",
    "support_tickets": "Customer Support Tickets",
    "cac_usd": "Customer Acquisition Cost ($)",
}

PRESETS = {
    "Balanced (Recommended)": {"window": 14, "z": 3.0, "iforest": True, "contam": 0.05},
    "Sensitive (Catch Early Warnings)": {"window": 14, "z": 2.4, "iforest": True, "contam": 0.08},
    "Strict (Only Major Crashes)": {"window": 21, "z": 3.6, "iforest": True, "contam": 0.03},
}


def pretty_metric(name: str) -> str:
    """Convert raw column names like 'daily_revenue_usd' into plain English."""
    if name in METRIC_LABELS:
        return METRIC_LABELS[name]
    cleaned = name.replace("_usd", " ($)").replace("_pct", " (%)").replace("_", " ").strip()
    return cleaned.title()


def plain_english_text(text: str) -> str:
    """Replace raw snake_case metric names and markdown backticks with friendly labels."""
    out = text
    for raw_col, friendly in METRIC_LABELS.items():
        out = out.replace(f"`{raw_col}`", friendly).replace(raw_col, friendly)
    return out.replace("`", "")


def plain_english_incident_story(inc: IncidentReport) -> str:
    """Translate an IncidentReport into jargon-free everyday business language."""
    lines = []
    for ev in inc.events[:4]:
        label = pretty_metric(ev.metric)
        word = "jumped" if ev.direction == "SPIKE" else "dropped"
        lines.append(
            f"- **{label}** {word} **{abs(ev.pct_change):.0f}%** "
            f"(hit **{ev.actual_value:,.2f}** vs usual **{ev.expected_value:,.2f}**)"
        )
    return "\n".join(lines)


def build_baseline_chart(
    series_df: pd.DataFrame,
    metric_name: str,
    height: int = 380,
) -> go.Figure:
    """Create a clean, easy-to-read Plotly chart with a green normal zone and red anomaly markers."""
    label = pretty_metric(metric_name)
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=series_df["date"],
            y=series_df["upper_bound"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series_df["date"],
            y=series_df["lower_bound"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(34, 197, 94, 0.14)",
            name="Normal Safe Range",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series_df["date"],
            y=series_df["expected"],
            mode="lines",
            line=dict(color="#94A3B8", width=1.5, dash="dot"),
            name="Expected Normal Trend",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=series_df["date"],
            y=series_df["actual"],
            mode="lines",
            line=dict(color="#38BDF8", width=2.5),
            name=f"Actual {label}",
        )
    )

    anom_pts = series_df[series_df["is_anomaly"]]
    if not anom_pts.empty:
        fig.add_trace(
            go.Scatter(
                x=anom_pts["date"],
                y=anom_pts["actual"],
                mode="markers",
                marker=dict(color="#EF4444", size=11, symbol="diamond", line=dict(color="#FFFFFF", width=1.5)),
                name="Unusual Spike / Drop",
            )
        )

    fig.update_layout(
        title=dict(text=f"{label} — Normal Range vs Actual", font=dict(size=15)),
        xaxis_title="Date",
        yaxis_title=label,
        hovermode="x unified",
        height=height + 36,
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        legend=dict(orientation="h", yanchor="top", y=-0.20, xanchor="center", x=0.5),
        margin=dict(l=16, r=16, t=44, b=110),
    )

    # Add a smooth cumulative timeline replay button (▶ Play) when series has >= 15 points
    n_pts = len(series_df)
    if n_pts >= 15:
        step = max(2, n_pts // 24)
        indices = list(range(step, n_pts, step))
        if indices[-1] != n_pts - 1:
            indices.append(n_pts - 1)
        frames = []
        for idx in indices:
            sub = series_df.iloc[: idx + 1]
            sub_anom = sub[sub["is_anomaly"]]
            frame_traces = [
                go.Scatter(x=sub["date"], y=sub["upper_bound"]),
                go.Scatter(x=sub["date"], y=sub["lower_bound"]),
                go.Scatter(x=sub["date"], y=sub["expected"]),
                go.Scatter(x=sub["date"], y=sub["actual"]),
            ]
            if not anom_pts.empty:
                frame_traces.append(go.Scatter(x=sub_anom["date"], y=sub_anom["actual"]))
            frames.append(go.Frame(data=frame_traces, name=str(idx)))
        fig.frames = frames
        fig.update_layout(
            updatemenus=[
                dict(
                    type="buttons",
                    showactive=False,
                    x=0.5,
                    y=-0.39,
                    xanchor="center",
                    yanchor="top",
                    bgcolor="rgba(30, 41, 59, 0.9)",
                    bordercolor="rgba(56, 189, 248, 0.45)",
                    font=dict(color="#E2E8F0", size=11),
                    buttons=[
                        dict(
                            label="▶ Replay",
                            method="animate",
                            args=[
                                None,
                                {
                                    "frame": {"duration": 70, "redraw": False},
                                    "fromcurrent": False,
                                    "transition": {"duration": 40, "easing": "cubic-in-out"},
                                },
                            ],
                        )
                    ],
                )
            ]
        )

    return fig


st.set_page_config(
    page_title="AI Anomaly Agent | Business Health Monitor",
    page_icon="🚨",
    layout="wide",
)

# Custom CSS for dynamic, clean, non-technical friendly UI
st.markdown(
    """
    <style>
      @keyframes fadeSlideUp {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
      }
      @keyframes accentSweep {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
      }
      @keyframes pulse-live {
        0% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0.65); }
        70% { box-shadow: 0 0 0 7px rgba(56, 189, 248, 0); }
        100% { box-shadow: 0 0 0 0 rgba(56, 189, 248, 0); }
      }
      .hero-box {
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.94), rgba(15, 23, 42, 0.98));
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 16px;
        padding: 20px 24px;
        margin-bottom: 16px;
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
      }
      .hero-box::before {
        content: "";
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 3px;
        background: linear-gradient(90deg, #38BDF8, #818CF8, #22C55E, #38BDF8);
        background-size: 250% 100%;
        animation: accentSweep 6s ease infinite;
      }
      .hero-top {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 12px;
        flex-wrap: wrap;
      }
      .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 7px;
        padding: 4px 11px;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.35);
        color: #7DD3FC;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.6px;
        text-transform: uppercase;
      }
      .live-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #38BDF8;
        animation: pulse-live 1.8s infinite;
      }
      .hero-title {
        font-size: 1.8rem;
        font-weight: 800;
        margin: 0 0 6px 0;
        color: #F8FAFC;
      }
      .hero-sub {
        font-size: 0.96rem;
        color: #CBD5E1;
        margin: 0;
      }
      .pipeline-strip {
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 10px;
        margin: 12px 0 18px 0;
      }
      .pipe-step {
        background: rgba(30, 41, 59, 0.74);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 12px;
        padding: 10px 14px;
        font-size: 0.86rem;
        color: #E2E8F0;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: fadeSlideUp 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
      }
      .pipe-step:nth-child(1) { animation-delay: 0.05s; }
      .pipe-step:nth-child(2) { animation-delay: 0.12s; }
      .pipe-step:nth-child(3) { animation-delay: 0.19s; }
      .pipe-step:nth-child(4) { animation-delay: 0.26s; }
      .pipe-step:hover {
        transform: translateY(-2px);
        border-color: rgba(56, 189, 248, 0.55);
        box-shadow: 0 8px 20px rgba(15, 23, 42, 0.45);
      }
      .pipe-step strong {
        display: block;
        color: #38BDF8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 2px;
      }
      .kpi-card {
        background: rgba(30, 41, 59, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.2);
        border-radius: 14px;
        padding: 16px 18px;
        height: 100%;
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: fadeSlideUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
      }
      .kpi-card:hover {
        transform: translateY(-3px);
        border-color: rgba(148, 163, 184, 0.45);
        box-shadow: 0 10px 24px rgba(2, 6, 23, 0.45);
      }
      .kpi-label {
        font-size: 0.82rem;
        color: #94A3B8;
        font-weight: 600;
        margin-bottom: 6px;
      }
      .kpi-val {
        font-size: 1.75rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.15;
      }
      .kpi-sub {
        font-size: 0.80rem;
        color: #CBD5E1;
        margin-top: 6px;
      }
      .status-pill-crit {
        display: inline-flex;
        align-items: center;
        gap: 10px;
        background: rgba(220, 38, 38, 0.16);
        border: 1px solid rgba(239, 68, 68, 0.55);
        color: #FCA5A5;
        padding: 10px 16px;
        border-radius: 12px;
        font-weight: 600;
        width: 100%;
        margin-bottom: 14px;
        animation: fadeSlideUp 0.45s ease both;
      }
      .status-pill-ok {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        background: rgba(22, 163, 74, 0.16);
        border: 1px solid rgba(34, 197, 94, 0.5);
        color: #86EFAC;
        padding: 10px 16px;
        border-radius: 12px;
        font-weight: 600;
        width: 100%;
        margin-bottom: 14px;
        animation: fadeSlideUp 0.45s ease both;
      }
      .pulse-dot {
        width: 10px;
        height: 10px;
        border-radius: 50%;
        background: #EF4444;
        box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7);
        animation: pulse-red 1.6s infinite;
        flex-shrink: 0;
      }
      @keyframes pulse-red {
        0% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0.7); }
        70% { box-shadow: 0 0 0 8px rgba(239, 68, 68, 0); }
        100% { box-shadow: 0 0 0 0 rgba(239, 68, 68, 0); }
      }
      .story-card {
        background: linear-gradient(160deg, rgba(15, 23, 42, 0.86), rgba(30, 41, 59, 0.72));
        border: 1px solid rgba(56, 189, 248, 0.3);
        border-radius: 14px;
        padding: 18px 20px;
        margin-bottom: 12px;
        transition: border-color 0.22s ease, box-shadow 0.22s ease;
        animation: fadeSlideUp 0.5s cubic-bezier(0.16, 1, 0.3, 1) both;
      }
      .story-card:hover {
        border-color: rgba(56, 189, 248, 0.6);
        box-shadow: 0 10px 26px rgba(15, 23, 42, 0.5);
      }
      @media (max-width: 900px) {
        .pipeline-strip { grid-template-columns: repeat(2, 1fr); }
      }
      @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after { animation: none !important; transition: none !important; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)

if not SAMPLE_XLSX.exists():
    save_sample_excel(SAMPLE_XLSX)

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
      <div class="hero-top">
        <div class="hero-title">🚨 AI Anomaly Agent — Smart Business Health Monitor</div>
        <span class="live-badge"><span class="live-dot"></span>Live Monitor</span>
      </div>
      <p class="hero-sub">
        Automatically reads your Excel spreadsheet, spots unusual spikes or drops, explains <strong>why it happened</strong> in plain English, and prepares an instant alert email.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar Controls (Simple first, Advanced tucked away) ---
with st.sidebar:
    st.header("📁 1. Choose Your Spreadsheet")
    source_mode = st.radio(
        "Data Source",
        ["Sample Store Data (120 Days)", "Upload Your Own Excel / CSV"],
        index=0,
    )

    uploaded_bytes: bytes | None = None
    uploaded_name: str | None = None
    selected_sheet: str | None = None

    if source_mode == "Upload Your Own Excel / CSV":
        uploaded_file = st.file_uploader("Drop `.xlsx` or `.csv` file here", type=["xlsx", "csv"])
        if uploaded_file is not None:
            uploaded_bytes = uploaded_file.getvalue()
            uploaded_name = uploaded_file.name
            if uploaded_name.lower().endswith(".xlsx"):
                sheets = list_excel_sheets(BytesIO(uploaded_bytes))
                selected_sheet = st.selectbox("Pick Excel Sheet", sheets)
    else:
        sample_sheets = list_excel_sheets(SAMPLE_XLSX)
        default_idx = sample_sheets.index("Daily_KPIs") if "Daily_KPIs" in sample_sheets else 0
        selected_sheet = st.selectbox("Excel Tab", sample_sheets, index=default_idx)
        st.download_button(
            "⬇️ Download Sample Excel",
            data=SAMPLE_XLSX.read_bytes(),
            file_name="ecommerce_kpis.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            help="Download, edit numbers in Excel, and upload back to see live detection!",
        )

    st.header("🎛️ 2. Alert Sensitivity")
    preset_name = st.selectbox("How picky should the detector be?", list(PRESETS.keys()), index=0)
    preset = PRESETS[preset_name]

    with st.expander("⚙️ Advanced Data Science Settings"):
        window = st.slider("Baseline Window (days)", min_value=7, max_value=30, value=preset["window"])
        z_threshold = st.slider("Anomaly Threshold (Z-Score)", min_value=2.0, max_value=4.5, value=preset["z"], step=0.1)
        use_iforest = st.checkbox("Use Multivariate Isolation Forest", value=preset["iforest"])
        contamination = st.slider("Isolation Forest Contamination", min_value=0.01, max_value=0.15, value=preset["contam"], step=0.01)
        provider_choice = st.selectbox(
            "AI Summary Engine (Free)",
            options=["auto", "offline", "ollama", "gemini"],
            format_func=lambda x: {
                "auto": "Auto (Free Offline + Ollama/Gemini if set)",
                "offline": "100% Free Offline Analyst",
                "ollama": "Local Ollama LLM (Free)",
                "gemini": "Google Gemini Free Tier",
            }[x],
        )

    st.header("✉️ 3. Email Alerts")
    recipients_raw = st.text_input("Send Alert To", value="manager@company.com")
    only_latest = st.checkbox("Alert only on today's latest issues", value=False)
    dry_run = st.checkbox("Preview Mode (No real email sent)", value=True)

    smtp_host = smtp_user = smtp_password = ""
    smtp_port = 587
    if not dry_run:
        with st.expander("SMTP Email Login", expanded=True):
            smtp_host = st.text_input("SMTP Host", value=os.getenv("SMTP_HOST", "smtp.gmail.com"))
            smtp_port = int(st.number_input("SMTP Port", value=587, step=1))
            smtp_user = st.text_input("Your Email", value=os.getenv("SMTP_USER", ""))
            smtp_password = st.text_input("App Password", type="password", value=os.getenv("SMTP_PASSWORD", ""))

# --- Load Data ---
try:
    if source_mode == "Upload Your Own Excel / CSV":
        if uploaded_bytes is None:
            st.info("👈 Upload any `.xlsx` or `.csv` file with a `date` column in the sidebar, or switch to the sample store data.")
            st.stop()
        df, date_col, metric_cols, dq_report = load_kpi_dataframe(
            BytesIO(uploaded_bytes),
            sheet_name=selected_sheet,
            source_label=uploaded_name,
        )
    else:
        if selected_sheet in ("Channel_Breakdown", "Scenario_Notes"):
            st.info(f"Viewing reference tab `{selected_sheet}`. Switch back to `Daily_KPIs` in the sidebar for live monitoring.")
            preview_df = pd.read_excel(SAMPLE_XLSX, sheet_name=selected_sheet, engine="openpyxl")
            st.dataframe(preview_df, width="stretch")
            st.stop()
        df, date_col, metric_cols, dq_report = load_kpi_dataframe(
            SAMPLE_XLSX,
            sheet_name=selected_sheet or "Daily_KPIs",
        )
except Exception as exc:
    st.error(f"Could not read that spreadsheet: {exc}")
    st.stop()

# --- Run Detection & AI Agent ---
detection: DetectionResult = detect_anomalies(
    df=df,
    date_col=date_col,
    metric_cols=metric_cols,
    window=window,
    z_threshold=z_threshold,
    use_isolation_forest=use_iforest,
    isolation_contamination=contamination,
)
brief = generate_agent_brief(
    df=df,
    metric_cols=metric_cols,
    detection=detection,
    provider_preference=provider_choice,
)

recipients = [r.strip() for r in recipients_raw.split(",") if r.strip()]
email_preview = dispatch_alert_email(
    brief=brief,
    source_name=dq_report.source_name,
    recipients=recipients,
    dry_run=True,
    only_latest=only_latest,
    latest_date=detection.latest_date,
)

# --- 4-Step Live Pipeline Strip ---
alert_step_label = (
    f"{len(brief.incidents)} Alert(s) Ready" if brief.incidents else "All Clear — No Alert Needed"
)
st.markdown(
    f"""
    <div class="pipeline-strip">
      <div class="pipe-step"><strong>1. Excel Read</strong>{dq_report.row_count} days • {len(metric_cols)} metrics</div>
      <div class="pipe-step"><strong>2. Unusual Shifts</strong>{len(detection.events)} anomaly signals found</div>
      <div class="pipe-step"><strong>3. Why It Happened</strong>{len(brief.incidents)} incident story(s) built</div>
      <div class="pipe-step"><strong>4. Email Trigger</strong>{alert_step_label}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Live Status Banner ---
if brief.overall_status == "CRITICAL_ALERT":
    st.markdown(
        f"""
        <div class="status-pill-crit">
          <span class="pulse-dot"></span>
          <span>ACTION NEEDED TODAY ({detection.latest_date}): {brief.incidents[0].title}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif brief.incidents:
    st.warning(f"Latest day ({detection.latest_date}) looks healthy, with {len(brief.incidents)} past incident(s) detected in history.")
else:
    st.markdown(
        f"""
        <div class="status-pill-ok">
          <span>✅ All {len(metric_cols)} business metrics look healthy as of {detection.latest_date}!</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

# --- Clean Custom KPI Cards (No awkward green arrows on dates!) ---
rev_val = (
    f"${brief.estimated_total_revenue_impact_usd:+,.0f}"
    if brief.estimated_total_revenue_impact_usd is not None
    else "N/A"
)
rev_color = "#FCA5A5" if (brief.estimated_total_revenue_impact_usd or 0) < 0 else "#86EFAC"

k1, k2, k3, k4 = st.columns(4)
k1.markdown(
    f"""<div class="kpi-card"><div class="kpi-label">📅 Days Checked</div><div class="kpi-val">{dq_report.row_count}</div><div class="kpi-sub">{dq_report.date_start} to {dq_report.date_end}</div></div>""",
    unsafe_allow_html=True,
)
k2.markdown(
    f"""<div class="kpi-card"><div class="kpi-label">🔍 Unusual Days Found</div><div class="kpi-val">{len(brief.incidents)}</div><div class="kpi-sub">{len(detection.events)} total metric shifts</div></div>""",
    unsafe_allow_html=True,
)
k3.markdown(
    f"""<div class="kpi-card"><div class="kpi-label">🚨 Broken Today</div><div class="kpi-val">{len(detection.active_latest_events)}</div><div class="kpi-sub">Metrics unusual on {detection.latest_date}</div></div>""",
    unsafe_allow_html=True,
)
k4.markdown(
    f"""<div class="kpi-card"><div class="kpi-label">💰 Revenue Impact</div><div class="kpi-val" style="color:{rev_color};">{rev_val}</div><div class="kpi-sub">Estimated across unusual days</div></div>""",
    unsafe_allow_html=True,
)

st.write("")

# --- Dynamic Interactive Tabs ---
tab_simple, tab_charts, tab_table, tab_email = st.tabs([
    "✨ Simple Overview (Start Here)",
    "📊 Deep-Dive Charts",
    "📋 Full Data & Numbers",
    "✉️ Email Alert Preview",
])

with tab_simple:
    if not brief.incidents:
        st.success("Everything is running normally! Pick any metric below to explore its trend.")
        chosen_metric = st.selectbox("Choose a metric to inspect", metric_cols, format_func=pretty_metric)
        st.plotly_chart(
            build_baseline_chart(detection.annotated_series[chosen_metric], chosen_metric),
            width="stretch",
            key="healthy_overview_chart",
        )
    else:
        # Dynamic incident switcher so user can click any incident date and see story + chart side by side!
        incident_options = {
            f"{'🔴' if inc.severity == 'CRITICAL' else '🟠'} {inc.date} — {inc.title}": inc
            for inc in brief.incidents
        }
        selected_inc_label = st.selectbox(
            "Pick an incident date to inspect what happened:",
            list(incident_options.keys()),
            index=0,
        )
        active_inc = incident_options[selected_inc_label]

        col_story, col_chart = st.columns([1.05, 1.35], gap="large")
        with col_story:
            st.markdown(
                f"""
                <div class="story-card">
                  <div style="font-size:0.8rem;color:#38BDF8;font-weight:700;text-transform:uppercase;">Plain-English Story • {active_inc.date}</div>
                  <h3 style="margin:6px 0 8px 0;color:#F8FAFC;">{active_inc.title}</h3>
                  <p style="color:#E2E8F0;font-size:0.95rem;margin-bottom:0;">{plain_english_text(active_inc.business_impact)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**What Changed That Day:**")
            st.markdown(plain_english_incident_story(active_inc))

            st.markdown("**Why the Agent Thinks This Happened:**")
            st.info(plain_english_text(active_inc.root_cause_hypothesis))

            st.markdown("**Recommended Next Steps:**")
            for idx, step in enumerate(active_inc.recommended_actions, start=1):
                st.markdown(f"{idx}. {step}")

        with col_chart:
            affected = active_inc.metrics_affected
            default_chart_metric = affected[0] if affected else metric_cols[0]
            chart_metric = st.radio(
                "View Metric Chart:",
                options=affected if affected else metric_cols[:4],
                format_func=pretty_metric,
                horizontal=True,
                key="overview_metric_pill",
            )
            st.plotly_chart(
                build_baseline_chart(detection.annotated_series[chart_metric], chart_metric, height=430),
                width="stretch",
                key="incident_overview_chart",
            )

with tab_charts:
    selected_metric = st.selectbox(
        "Inspect Any Metric Time Series",
        metric_cols,
        index=0,
        format_func=pretty_metric,
    )
    st.plotly_chart(
        build_baseline_chart(detection.annotated_series[selected_metric], selected_metric, height=430),
        width="stretch",
        key="deepdive_series_chart",
    )

    if brief.top_correlations:
        st.subheader("Which Metrics Move Together? (Cross-Metric Correlations)")
        corr_df = pd.DataFrame(brief.top_correlations)
        corr_df["Pair"] = corr_df["metric_a"].map(pretty_metric) + "  ↔  " + corr_df["metric_b"].map(pretty_metric)
        fig_corr = go.Figure(
            go.Bar(
                x=corr_df["correlation"],
                y=corr_df["Pair"],
                orientation="h",
                marker_color=["#22C55E" if v >= 0 else "#EF4444" for v in corr_df["correlation"]],
            )
        )
        fig_corr.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15, 23, 42, 0.45)",
            xaxis_title="Correlation (-1 = opposite, +1 = move together)",
            yaxis=dict(autorange="reversed"),
            height=330,
            margin=dict(l=16, r=16, t=16, b=16),
        )
        st.plotly_chart(fig_corr, width="stretch", key="deepdive_corr_chart")

with tab_table:
    st.subheader("All Unusual Readings Found")
    if detection.events:
        sev_filter = st.multiselect(
            "Filter by Severity",
            options=["CRITICAL", "MEDIUM", "LOW"],
            default=["CRITICAL", "MEDIUM", "LOW"],
        )
        filtered = [e for e in detection.events if e.severity in sev_filter]
        table_df = pd.DataFrame([
            {
                "Date": e.date,
                "Metric": pretty_metric(e.metric),
                "Actual": e.actual_value,
                "Expected": e.expected_value,
                "Change %": f"{e.pct_change:+.1f}%",
                "Direction": "📈 Spike" if e.direction == "SPIKE" else "📉 Drop",
                "Severity": e.severity,
                "Confidence": f"{int(e.confidence * 100)}%",
                "Detectors": ", ".join(e.detectors_triggered),
            }
            for e in filtered
        ])
        st.dataframe(table_df, width="stretch", hide_index=True)
        st.download_button(
            "⬇️ Download Anomaly Report (CSV)",
            data=table_df.to_csv(index=False).encode("utf-8"),
            file_name="anomaly_events.csv",
            mime="text/csv",
        )
    else:
        st.info("No anomalies detected under current settings.")

    st.subheader("Spreadsheet Health Check")
    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Metrics Monitored", len(dq_report.metric_columns))
    h2.metric("Missing Cells Fixed", dq_report.missing_cells_filled)
    h3.metric("Duplicate Dates Merged", dq_report.duplicate_dates_merged)
    h4.metric("Date Gaps Found", dq_report.date_gaps_detected)

with tab_email:
    st.subheader("Automated Alert Email Ready to Send")
    if st.button("🚀 Trigger Email Alert Now", type="primary"):
        send_res = dispatch_alert_email(
            brief=brief,
            source_name=dq_report.source_name,
            recipients=recipients,
            dry_run=dry_run,
            smtp_host=smtp_host or None,
            smtp_port=smtp_port,
            smtp_user=smtp_user or None,
            smtp_password=smtp_password or None,
            only_latest=only_latest,
            latest_date=detection.latest_date,
        )
        if send_res.sent:
            st.success(send_res.message)
        else:
            st.info(send_res.message)

    if email_preview.html_body:
        st.markdown(f"**Subject:** `{email_preview.subject}`")
        st.markdown(f"**To:** `{', '.join(email_preview.recipients)}`")
        st.download_button(
            "⬇️ Download Email HTML",
            data=email_preview.html_body.encode("utf-8"),
            file_name="anomaly_alert_email.html",
            mime="text/html",
        )
        st.html(email_preview.html_body)
    else:
        st.info(email_preview.message)
