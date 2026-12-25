"""Generate realistic multi-sheet E-commerce / SaaS KPI Excel data with correlated anomalies."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import numpy as np
import pandas as pd


def generate_ecommerce_kpis(
    days: int = 120,
    end_date: date | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    """Create 120 days of synthetic E-commerce KPIs and channel breakdowns with realistic anomalies.

    Returns:
        Tuple of (daily_kpis_df, channel_breakdown_df, injected_incidents_metadata).
    """
    rng = np.random.default_rng(seed)
    final_date = end_date or date(2026, 12, 24)
    dates = pd.date_range(end=final_date, periods=days, freq="D")

    # Gentle organic growth trend + day-of-week seasonality (higher Fri-Sun traffic)
    t = np.arange(days, dtype=float)
    growth = 1.0 + 0.14 * (t / max(days - 1, 1))
    dow = dates.day_of_week.to_numpy()
    weekend_boost = np.where(dow >= 4, 1.16, 0.95)
    monday_dip = np.where(dow == 0, 0.90, 1.0)
    seasonal = weekend_boost * monday_dip

    sessions = np.round(14500 * growth * seasonal * rng.normal(1.0, 0.035, days)).astype(int)
    conversion_rate = np.clip(3.35 * rng.normal(1.0, 0.03, days), 0.4, 8.0)
    avg_order_value = np.round(78.5 * rng.normal(1.0, 0.028, days), 2)
    checkout_error_rate = np.clip(1.15 * rng.normal(1.0, 0.08, days), 0.3, 25.0)
    bounce_rate = np.clip(38.5 * rng.normal(1.0, 0.035, days), 18.0, 88.0)
    refund_rate = np.clip(2.40 * rng.normal(1.0, 0.06, days), 0.5, 20.0)
    support_tickets = np.round(85 * growth * rng.normal(1.0, 0.06, days)).astype(int)

    # Inject realistic correlated incidents so the DS detector & root-cause agent shine
    incidents: list[dict[str, str]] = []

    # Incident 1: Paid Traffic Bot / Bad Ad Targeting Surge (around day 42-43)
    idx_bot = [42, 43]
    sessions[idx_bot] = (sessions[idx_bot] * 2.25).astype(int)
    bounce_rate[idx_bot] = [71.4, 68.9]
    conversion_rate[idx_bot] = [1.55, 1.62]
    incidents.append({
        "date": str(dates[42].date()),
        "name": "Paid Traffic Quality Drop / Bot Surge",
        "pattern": "Sessions +125% & Bounce Rate ~70% while Conversion Rate halved.",
    })

    # Incident 2: Promo Pricing Glitch / High-AOV Spike followed by Refunds (day 76)
    avg_order_value[76] = round(avg_order_value[76] * 1.68, 2)
    refund_rate[78] = 6.9
    refund_rate[79] = 6.4
    incidents.append({
        "date": str(dates[76].date()),
        "name": "Cart Pricing Anomaly & Delayed Refund Spike",
        "pattern": "AOV spiked +68% on day 76 followed by Refund Rate jumping ~2.8x.",
    })

    # Incident 3: Active Latest-Day Payment Gateway Outage (last 2 days, including final_date!)
    # Ensures running the pipeline immediately catches an active critical incident.
    idx_outage = [days - 2, days - 1]
    checkout_error_rate[idx_outage] = [8.4, 12.6]
    conversion_rate[idx_outage] = [1.95, 1.38]
    support_tickets[idx_outage] = [195, 284]
    incidents.append({
        "date": str(dates[-1].date()),
        "name": "Active Payment Gateway Outage",
        "pattern": "Checkout Error Rate surged to 12.6%, driving Conversion & Revenue down ~58%.",
    })

    orders = np.maximum(1, np.round(sessions * (conversion_rate / 100.0)).astype(int))
    daily_revenue = np.round(orders * avg_order_value, 2)
    cac_usd = np.round(21.5 * rng.normal(1.0, 0.04, days), 2)
    cac_usd[idx_bot] = [34.8, 33.2]

    daily_df = pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "daily_revenue_usd": daily_revenue,
        "sessions": sessions,
        "orders": orders,
        "conversion_rate_pct": np.round(conversion_rate, 2),
        "avg_order_value_usd": avg_order_value,
        "checkout_error_rate_pct": np.round(checkout_error_rate, 2),
        "bounce_rate_pct": np.round(bounce_rate, 2),
        "refund_rate_pct": np.round(refund_rate, 2),
        "support_tickets": support_tickets,
        "cac_usd": cac_usd,
    })

    # Second Excel sheet: Channel Breakdown (last 30 days) for multi-sheet realism
    channels = ["Organic Search", "Paid Search", "Paid Social", "Email & Lifecycle", "Direct"]
    channel_shares = [0.34, 0.26, 0.18, 0.12, 0.10]
    channel_rows = []
    for i in range(max(0, days - 30), days):
        row_date = dates[i].strftime("%Y-%m-%d")
        tot_sess = int(daily_df.loc[i, "sessions"])
        tot_rev = float(daily_df.loc[i, "daily_revenue_usd"])
        for ch, share in zip(channels, channel_shares):
            jitter = float(rng.normal(1.0, 0.05))
            ch_sess = max(10, int(round(tot_sess * share * jitter)))
            ch_rev = round(tot_rev * share * jitter, 2)
            channel_rows.append({
                "date": row_date,
                "channel": ch,
                "sessions": ch_sess,
                "revenue_usd": ch_rev,
            })
    channel_df = pd.DataFrame(channel_rows)

    return daily_df, channel_df, incidents


def save_sample_excel(output_path: str | Path = "data/ecommerce_kpis.xlsx") -> Path:
    """Write the generated multi-sheet KPI workbook to disk."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    daily_df, channel_df, incidents = generate_ecommerce_kpis()
    notes_df = pd.DataFrame(incidents)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        daily_df.to_excel(writer, sheet_name="Daily_KPIs", index=False)
        channel_df.to_excel(writer, sheet_name="Channel_Breakdown", index=False)
        notes_df.to_excel(writer, sheet_name="Scenario_Notes", index=False)

    return path


if __name__ == "__main__":
    saved = save_sample_excel()
    print(f"Generated sample Excel workbook at: {saved}")
