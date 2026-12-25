# AI Anomaly Agent — Automated Excel KPI Monitor & Root-Cause Analyst

An end-to-end **Data Science & AI Agent** project that ingests business spreadsheets (`.xlsx` / `.csv`), detects univariate and multivariate KPI anomalies using robust statistics and machine learning, diagnoses probable root causes with business context, and triggers formatted HTML email alerts — **100% free to run locally with zero paid API keys required**.

![AI Anomaly Agent Dashboard](docs/dashboard_preview.png)

---

## Architecture

```text
Excel / CSV Workbook (Daily KPIs)
        │
        ▼
[1. Ingestion & Data Quality]   ──► Auto-detects date & numeric KPIs, merges duplicates, interpolates gaps
        │
        ▼
[2. DS Anomaly Detection Engine]
    ├── Rolling Modified Z-Score (MAD)        ──► Outlier-resistant rolling baseline
    ├── Weekday-Adjusted Seasonal Z-Score     ──► Prevents normal weekend/Monday false alarms
    └── Multivariate Isolation Forest (Sklearn)► Detects joint multi-metric breakdowns
        │
        ▼
[3. AI Business-Context & Root-Cause Agent]
    ├── Cross-metric correlation & funnel causal heuristics (100% free offline default)
    └── Optional free LLM polish via Local Ollama or Google Gemini Free Tier
        │
        ▼
[4. Alerting & Interactive Dashboard]
    ├── Automated HTML Email Alert (SMTP or Dry-Run preview)
    └── Streamlit Interactive UI + CLI Pipeline + JSON/CSV Exports
```

---

## Key Features

- **Multi-Sheet Excel & CSV Ingestion (`src/ingestion.py`):** Automatically detects date columns, coerces formatted currency/numeric metrics, merges duplicate timestamps, and produces a data quality audit.
- **Data Science Rigor (`src/detector.py`):**
  - Uses **Median Absolute Deviation (MAD)** instead of raw standard deviation so past spikes don't corrupt future thresholds.
  - Applies **Day-of-Week Seasonal Adjustment** so normal Friday–Sunday traffic peaks don't trigger false alerts.
  - Runs **Scikit-learn Isolation Forest** on rolling residuals to catch multi-KPI anomalies.
- **Free Business-Context Root-Cause Engine (`src/agent.py`):**
  - Correlates simultaneous anomalies (e.g., *Checkout Error Rate +995% → Conversion Rate -58% → Revenue -58% + Support Tickets +220%*) into actionable incident reports with estimated dollar impact.
  - Works **100% offline for free**, with optional plug-in support for local **Ollama** or **Google Gemini Free Tier**.
- **Automated Email Alerting (`src/emailer.py`):** Generates styled HTML + plain-text alert emails with severity badges, metric comparison tables, and next steps. Supports **Dry-Run preview mode** (saves HTML locally) and live **SMTP** delivery.
- **Interactive Streamlit Dashboard (`app.py`) & CLI (`main.py`):** Upload custom `.xlsx`/`.csv` files, tune sensitivity sliders, inspect Plotly baseline bands, and preview/send alerts.

---

## Quickstart

### 1. Create Environment & Install Dependencies
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the CLI Pipeline (Generates Sample Excel + Runs Agent + Saves Email Preview)
```bash
python main.py --input data/ecommerce_kpis.xlsx --sheet Daily_KPIs
```
Outputs are saved to `reports/latest_report.json`, `reports/latest_alert_email.html`, and `reports/latest_alert_email.txt`.

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### 4. Run Automated Tests
```bash
pytest -v
```

---

## Optional: Free LLM & Live Email Setup

Copy `.env.example` to `.env` if you want to enable optional free LLMs or live Gmail SMTP alerts:
- **Local Ollama (100% Free):** Set `OLLAMA_MODEL=llama3.2`
- **Google Gemini Free Tier:** Set `GEMINI_API_KEY=your_key`
- **Live SMTP Email:** Set `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD`, and run with `--send-email` (or uncheck Dry-Run in Streamlit).

---

## Resume Bullet Points (Ready to Customize)

- **Built an end-to-end AI KPI Anomaly Agent in Python** to automate business monitoring across Excel/CSV pipelines, combining **Rolling MAD Z-Score**, **weekday-adjusted seasonal residuals**, and **Scikit-learn Isolation Forest** to cut false positives on seasonal metrics.
- **Designed a causal root-cause & business-impact engine** that correlates multi-metric anomalies (e.g., checkout errors vs. conversion rate and revenue) into executive summaries and automated **HTML email alerts** via SMTP, deployed with an interactive **Streamlit + Plotly** dashboard and **pytest** validation suite.
