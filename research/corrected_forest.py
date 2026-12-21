"""Frozen corrected Delhi forest (no PSI) for prospective logging.

  python research/corrected_forest.py freeze   # rebuild research/frozen/delhi_corrected.joblib
  python research/corrected_forest.py log      # append today's forecasts to outputs/corrected_forecast_log.csv

The model is the Chronological_no_PSI forest of research/chronological_validation.py:
same features, same 778/389/389 split ending 8 Nov 2026, same forest settings and seed,
Platt calibration on the validation dates. The alert line is its own validation-F1
threshold (about 0.136236). freeze stops if the rebuilt model does not reproduce the
published test AP and threshold. log never retrains and never overwrites a row.
"""
import datetime as dt
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score

HERE = Path(__file__).resolve().parents[1]
ARTIFACT = HERE / "research/frozen/delhi_corrected.joblib"
LOG = HERE / "outputs/corrected_forecast_log.csv"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
CUTOFF = "2026-11-08"
PIPELINES = {"delhi": "logs/delhi_runs", "pune": "logs/api_runs", "lucknow": "logs/lucknow_runs"}
COLS = ("max_hourly_jump max_stagnation_run invalid_value_count max_hourly_jump_roll7 "
        "freshness_lag_hours rows_vs_expected_ratio hazard_exceed_count duration_seconds "
        "duration_vs_baseline api_latency_mean api_latency_vs_baseline api_latency_roll7_std "
        "runtime_warn_last7 dq_fail_today sla_fail_today fails_last7 days_since_fail "
        "month_sin month_cos").split()
LOG_COLS = ["pipeline", "made_from", "for_date", "risk", "alert", "threshold", "model",
            "logged_at", "run_event", "run_id"]


def features(table):
    """Same feature rules as research/chronological_validation.py, without PSI."""
    d = pd.read_csv(HERE / table / "pipeline_runs.csv")
    d = d.sort_values(["run_date", "start_time"]).drop_duplicates("run_date", keep="last").reset_index(drop=True)
    date = pd.to_datetime(d.run_date)
    d["dq_fail_today"] = d.failure_type.eq("DATA_QUALITY_FAILURE").astype(int)
    d["sla_fail_today"] = d.failure_type.eq("API_SLA_BREACH").astype(int)
    fail = d.overall_status.eq("FAIL")
    d["fails_last7"] = fail.rolling(7, min_periods=1).sum()
    d["runtime_warn_last7"] = d.warning_reason.fillna("").str.contains("HIGH_RUNTIME").rolling(7, min_periods=1).sum()
    d["days_since_fail"] = (date - date.where(fail).ffill()).dt.days.fillna(365).clip(upper=365)
    d["month_sin"] = np.sin(2 * np.pi * date.dt.month / 12)
    d["month_cos"] = np.cos(2 * np.pi * date.dt.month / 12)
    d["max_hourly_jump_roll7"] = d.max_hourly_jump.rolling(7, min_periods=1).mean()
    for raw, derived in [("duration_seconds", "duration_vs_baseline"), ("api_latency_mean", "api_latency_vs_baseline")]:
        d[derived] = d[raw] - d[raw].shift().rolling(7, min_periods=1).mean().fillna(d[raw])
    d["api_latency_roll7_std"] = d.api_latency_mean.rolling(7, min_periods=1).std(ddof=0)
    return d


def score(art, d):
    X = d[art["features"]].fillna(art["medians"])
    raw = np.clip(art["forest"].predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    return art["calibrator"].predict_proba(np.log(raw / (1 - raw)).reshape(-1, 1))[:, 1]


def freeze():
    d = features(PIPELINES["delhi"]).query("run_date <= @CUTOFF").reset_index(drop=True)
    assert len(d) == 1557 and d.run_date.iloc[-1] == CUTOFF
    y = d.dq_fail_today.shift(-1).iloc[:-1].astype(int)
    X = d[COLS].iloc[:-1]
    train, val, test = slice(0, 778), slice(778, 1167), slice(1167, 1556)
    X = X.loc[:, X.iloc[train].nunique() > 1]
    medians = X.iloc[train].median()
    X = X.fillna(medians)
    rf = RandomForestClassifier(n_estimators=500, min_samples_leaf=20, max_depth=6, max_features="sqrt",
                                random_state=42, n_jobs=-1).fit(X.iloc[train], y.iloc[train])
    raw = np.clip(rf.predict_proba(X)[:, 1], 1e-6, 1 - 1e-6)
    z = np.log(raw / (1 - raw)).reshape(-1, 1)
    cal = LogisticRegression(C=1000).fit(z[val], y.iloc[val])
    s = cal.predict_proba(z)[:, 1]
    yv = y.iloc[val]
    threshold = max(sorted(set(s[val])), key=lambda c: f1_score(yv, s[val] >= c))
    ap = average_precision_score(y.iloc[test], s[test])
    print(f"test AP {ap:.6f}, validation-F1 threshold {threshold:.6f}")
    assert abs(ap - 0.229318) < 5e-6 and abs(threshold - 0.136236) < 5e-6, "does not reproduce the paper"
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"forest": rf, "calibrator": cal, "features": list(X.columns), "medians": medians,
                 "threshold": float(threshold), "cutoff": CUTOFF, "test_ap": float(ap),
                 "model": "corrected_forest_no_psi"}, ARTIFACT)
    print("saved", ARTIFACT.relative_to(HERE))


def log():
    art = joblib.load(ARTIFACT)
    old = pd.read_csv(LOG, dtype=str, keep_default_na=False) if LOG.is_file() else pd.DataFrame(columns=LOG_COLS)
    new = []
    for pipe, table in PIPELINES.items():
        if not (HERE / table / "pipeline_runs.csv").is_file():
            continue
        d = features(table)
        last = d.iloc[[-1]]
        day = last.run_date.iloc[0]
        if ((old.pipeline == pipe) & (old.made_from == day)).any():
            continue  # already logged; never overwrite a forecast
        risk = float(score(art, last)[0])
        new.append({"pipeline": pipe, "made_from": day,
                    "for_date": (dt.date.fromisoformat(day) + dt.timedelta(days=1)).isoformat(),
                    "risk": risk, "alert": int(risk >= art["threshold"]), "threshold": art["threshold"],
                    "model": art["model"], "logged_at": dt.datetime.now(IST).isoformat(timespec="microseconds"),
                    "run_event": os.environ.get("GITHUB_EVENT_NAME", "local"),
                    "run_id": os.environ.get("GITHUB_RUN_ID", "")})
    if new:
        pd.concat([old, pd.DataFrame(new)], ignore_index=True)[LOG_COLS].to_csv(LOG, index=False)
    print(f"corrected forest: {len(new)} new forecast(s) logged")


if __name__ == "__main__":
    {"freeze": freeze, "log": log}[sys.argv[1] if len(sys.argv) > 1 else "log"]()
