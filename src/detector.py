"""Data Science Anomaly Detection Engine (Rolling MAD Z-Score, Weekday-Adjusted Residual, Isolation Forest)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler


@dataclass
class AnomalyEvent:
    """Structured representation of a detected KPI anomaly."""

    date: str
    metric: str
    actual_value: float
    expected_value: float
    lower_bound: float
    upper_bound: float
    pct_change: float
    z_score: float
    seasonal_z_score: float
    is_multivariate_outlier: bool
    direction: str  # "SPIKE" | "DROP"
    severity: str   # "LOW" | "MEDIUM" | "CRITICAL"
    confidence: float
    detectors_triggered: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class DetectionResult:
    """Full output of the anomaly detection pipeline across all metrics."""

    events: list[AnomalyEvent]
    annotated_series: dict[str, pd.DataFrame]
    multivariate_dates: list[str]
    latest_date: str
    active_latest_events: list[AnomalyEvent]


def _robust_mad_scale(values: np.ndarray) -> tuple[float, float]:
    """Return median and consistent MAD-based scale estimate, guarding against zero variance."""
    median = float(np.median(values))
    abs_dev = np.abs(values - median)
    mad = float(np.median(abs_dev))
    scale = 1.4826 * mad
    if scale < 1e-9:
        std = float(np.std(values))
        scale = std if std > 1e-9 else max(abs(median) * 0.05, 1e-6)
    return median, scale


def _classify_severity(abs_z: float, z_threshold: float, multivariate_flag: bool) -> tuple[str, float]:
    """Map statistical extremity and ensemble agreement into severity and confidence [0, 1]."""
    score = abs_z / max(z_threshold, 1.0)
    if multivariate_flag:
        score += 0.35

    if score >= 1.85 or abs_z >= z_threshold * 1.75:
        severity = "CRITICAL"
    elif score >= 1.3 or abs_z >= z_threshold * 1.25:
        severity = "MEDIUM"
    else:
        severity = "LOW"

    confidence = float(np.clip(0.55 + 0.14 * (abs_z - z_threshold) + (0.15 if multivariate_flag else 0.0), 0.50, 0.99))
    return severity, round(confidence, 2)


def _compute_multivariate_outliers(
    df: pd.DataFrame,
    date_col: str,
    metric_cols: list[str],
    contamination: float = 0.05,
) -> set[str]:
    """Run Isolation Forest on rolling first-differences across all numeric KPIs."""
    if len(df) < 15 or len(metric_cols) < 2:
        return set()

    # Use rolling z-normalized residuals so organic growth doesn't look like an outlier
    feature_df = pd.DataFrame(index=df.index)
    for col in metric_cols:
        series = df[col].astype(float)
        rolling_med = series.rolling(window=14, min_periods=5).median().shift(1)
        rolling_med = rolling_med.bfill().fillna(series.median())
        denom = rolling_med.abs().clip(lower=1e-6)
        feature_df[col] = (series - rolling_med) / denom

    scaled = RobustScaler().fit_transform(feature_df.fillna(0.0))
    model = IsolationForest(
        n_estimators=150,
        contamination=min(max(contamination, 0.01), 0.2),
        random_state=42,
    )
    preds = model.fit_predict(scaled)
    outlier_dates = set(df.loc[preds == -1, date_col].dt.strftime("%Y-%m-%d").tolist())
    return outlier_dates


def detect_anomalies(
    df: pd.DataFrame,
    date_col: str,
    metric_cols: list[str],
    window: int = 14,
    z_threshold: float = 3.0,
    use_isolation_forest: bool = True,
    isolation_contamination: float = 0.05,
) -> DetectionResult:
    """Detect univariate (Rolling MAD + Weekday-Adjusted) and multivariate KPI anomalies."""
    work_df = df.sort_values(date_col).reset_index(drop=True).copy()
    multivariate_dates = (
        _compute_multivariate_outliers(work_df, date_col, metric_cols, isolation_contamination)
        if use_isolation_forest
        else set()
    )

    events: list[AnomalyEvent] = []
    annotated_series: dict[str, pd.DataFrame] = {}
    weekdays = work_df[date_col].dt.day_of_week

    for metric in metric_cols:
        values = work_df[metric].astype(float).to_numpy()
        n = len(values)
        expected_arr = np.zeros(n, dtype=float)
        lower_arr = np.zeros(n, dtype=float)
        upper_arr = np.zeros(n, dtype=float)
        z_arr = np.zeros(n, dtype=float)
        seasonal_z_arr = np.zeros(n, dtype=float)
        anomaly_flags = np.zeros(n, dtype=bool)

        # Pre-compute weekday-specific medians for seasonal adjustment when >= 28 rows
        use_weekday_adj = n >= 28
        overall_median = float(np.median(values)) if n else 0.0
        weekday_factors: dict[int, float] = {}
        if use_weekday_adj and abs(overall_median) > 1e-9:
            for wd in range(7):
                wd_vals = values[weekdays == wd]
                weekday_factors[wd] = float(np.median(wd_vals) / overall_median) if len(wd_vals) >= 2 else 1.0
        else:
            weekday_factors = {wd: 1.0 for wd in range(7)}

        # Global robust scale prevents small rolling windows (e.g., 14 days) from collapsing MAD to near-zero
        all_wd_factors = np.array([weekday_factors.get(int(wd), 1.0) for wd in weekdays])
        _, global_scale = _robust_mad_scale(values)
        _, global_deseasoned_scale = _robust_mad_scale(values / np.clip(all_wd_factors, 0.2, 5.0))

        for i in range(n):
            start = max(0, i - window)
            hist = values[start:i]
            if len(hist) < max(5, min(window // 2, 7)):
                # Warm-up period: evaluate against initial baseline without flagging early warm-up points
                base = float(np.median(values[: max(i + 1, 1)]))
                expected_arr[i] = base
                lower_arr[i] = base
                upper_arr[i] = base
                continue

            med, local_scale = _robust_mad_scale(hist)
            finite_sample_adj = float(np.sqrt(1.0 + 2.0 / max(len(hist), 5)))
            scale = max(local_scale, 0.75 * global_scale) * finite_sample_adj

            wd_factor = weekday_factors.get(int(weekdays.iloc[i]), 1.0)
            hist_wd_factors = np.array([weekday_factors.get(int(weekdays.iloc[j]), 1.0) for j in range(start, i)])
            deseasoned_hist = hist / np.clip(hist_wd_factors, 0.2, 5.0)
            deseasoned_med, local_deseasoned_scale = _robust_mad_scale(deseasoned_hist)
            deseasoned_scale = max(local_deseasoned_scale, 0.75 * global_deseasoned_scale) * finite_sample_adj

            expected = deseasoned_med * wd_factor if use_weekday_adj else med
            band_scale = deseasoned_scale * wd_factor if use_weekday_adj else scale

            z_val = (values[i] - med) / scale
            seas_z_val = (values[i] - expected) / max(band_scale, 1e-9)

            expected_arr[i] = expected
            lower_arr[i] = expected - z_threshold * band_scale
            upper_arr[i] = expected + z_threshold * band_scale
            z_arr[i] = z_val
            seasonal_z_arr[i] = seas_z_val

            date_str = str(work_df.loc[i, date_col].date())
            is_mv = date_str in multivariate_dates
            pct_chg = ((values[i] - expected) / abs(expected) * 100.0) if abs(expected) > 1e-9 else 0.0
            practical_significance = abs(pct_chg) >= 15.0 or abs(seas_z_val) >= z_threshold * 1.4 or is_mv

            mad_hit = abs(z_val) >= z_threshold
            seas_hit = abs(seas_z_val) >= z_threshold

            # Require seasonal Z-score confirmation + practical significance to prevent alert fatigue
            triggered: list[str] = []
            if mad_hit:
                triggered.append("Rolling MAD Z-Score")
            if seas_hit:
                triggered.append("Weekday-Adjusted Z-Score")
            if is_mv and (abs(seas_z_val) >= max(2.2, z_threshold * 0.75) or mad_hit):
                triggered.append("Isolation Forest (Multivariate)")

            # Ensemble rule: require >=2 detectors OR high-conviction (>1.25x threshold) seasonal deviation
            high_conviction_seas = abs(seas_z_val) >= z_threshold * 1.25
            ensemble_hit = (
                (seas_hit and (mad_hit or is_mv or high_conviction_seas))
                or (mad_hit and (not use_weekday_adj or is_mv))
            )

            if practical_significance and ensemble_hit:
                anomaly_flags[i] = True
                primary_abs_z = max(abs(seas_z_val), abs(z_val))
                severity, confidence = _classify_severity(primary_abs_z, z_threshold, is_mv)
                events.append(
                    AnomalyEvent(
                        date=date_str,
                        metric=metric,
                        actual_value=round(float(values[i]), 2),
                        expected_value=round(float(expected), 2),
                        lower_bound=round(float(lower_arr[i]), 2),
                        upper_bound=round(float(upper_arr[i]), 2),
                        pct_change=round(float(pct_chg), 2),
                        z_score=round(float(z_val), 2),
                        seasonal_z_score=round(float(seas_z_val), 2),
                        is_multivariate_outlier=is_mv,
                        direction="SPIKE" if values[i] >= expected else "DROP",
                        severity=severity,
                        confidence=confidence,
                        detectors_triggered=triggered,
                    )
                )

        annotated_series[metric] = pd.DataFrame({
            "date": work_df[date_col],
            "actual": values,
            "expected": expected_arr,
            "lower_bound": lower_arr,
            "upper_bound": upper_arr,
            "z_score": z_arr,
            "seasonal_z_score": seasonal_z_arr,
            "is_anomaly": anomaly_flags,
        })

    # Sort newest & highest severity first
    severity_rank = {"CRITICAL": 0, "MEDIUM": 1, "LOW": 2}
    events.sort(key=lambda e: (e.date, -severity_rank.get(e.severity, 3)), reverse=True)

    latest_date = str(work_df[date_col].max().date())
    active_latest = [e for e in events if e.date == latest_date]

    return DetectionResult(
        events=events,
        annotated_series=annotated_series,
        multivariate_dates=sorted(multivariate_dates, reverse=True),
        latest_date=latest_date,
        active_latest_events=active_latest,
    )
