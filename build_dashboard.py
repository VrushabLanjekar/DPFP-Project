"""
build_dashboard.py
---------------------------------
Builds the Pipeline Radar dashboard from the latest data and model.

  1. Scores every watched pipeline with outputs/dpfp_model.joblib
     (risk that the NEXT day's run is a data-quality failure).
  2. Adds a 3-day outlook (days t+2 and t+3) from horizon_models.py.
  3. Appends today's forecasts to outputs/forecast_log.csv, so every forecast
     is kept exactly as it was made (honest, out-of-sample history).
  4. Writes dashboard/data.json and a self-contained dashboard/index.html
     (data inlined, so the page opens by double-click or on any static host).

Run after run_daily.py (the GitHub Action does this every morning):
    python build_dashboard.py

To watch another pipeline, add one entry to PIPELINES below. Its run log must
have the same columns as logs/*/pipeline_runs.csv (see REQUIRED_COLUMNS).
"""
import datetime as dt
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

import horizon_models
from research.pm25_onsets import largest_jump
from live_evaluation import write_evaluation
from retrain_weekly import _parse_run_dates

HERE = Path(__file__).resolve().parent
OUT = HERE / "dashboard"
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

PIPELINES = [
    {"id": "delhi", "name": "air_quality_delhi", "source": "Open-Meteo air-quality API, Delhi",
     "table": "logs/delhi_runs", "owner": "DPFP project", "config": "config/config_delhi.yaml"},
    {"id": "pune", "name": "air_quality_pune", "source": "Open-Meteo air-quality API, Pune",
     "table": "logs/api_runs", "owner": "DPFP project", "config": "config/config.yaml"},
]

REQUIRED_COLUMNS = [
    "run_date", "start_time", "overall_status", "failure_type", "warning_status", "warning_reason",
    "rows_processed", "drift_psi_mean", "drift_psi_max", "max_hourly_jump", "max_stagnation_run",
    "invalid_value_count", "freshness_lag_hours", "rows_vs_expected_ratio", "hazard_exceed_count",
    "duration_seconds", "duration_vs_baseline", "api_latency_mean", "api_latency_vs_baseline",
    "api_latency_roll7_std",
]

HISTORY_DAYS = 120          # days of history shown on the dashboard
MIN_FAILURES_CONFIDENT = 30  # fewer past failures than this -> "low confidence" label

# Plain-language reason for each model feature, when it pushes the risk UP.
REASON = {
    "max_hourly_jump": "Sudden jumps in readings",
    "max_hourly_jump_roll7": "Many sudden jumps this week",
    "month_cos": "Time of year: failures are more common now",
    "month_sin": "Time of year: failures are more common now",
    "fails_last7": "Failed recently; failures come in groups",
    "days_since_fail": "A failure happened recently",
    "api_latency_vs_baseline": "Source speed changed",
    "api_latency_mean": "Source is slow",
    "api_latency_roll7_std": "Source speed is unstable",
    "duration_vs_baseline": "Run took longer than usual",
    "duration_seconds": "Slow run",
    "drift_psi_mean": "Data looks different from normal",
    "drift_psi_max": "Data looks different from normal",
    "drift_psi_mean_roll7": "Data looks unusual this week",
    "max_stagnation_run": "A sensor got stuck",
    "invalid_value_count": "Invalid values",
    "hazard_exceed_count": "Extreme readings",
    "dq_fail_today": "The latest run failed",
    "sla_fail_today": "Source was too slow in the latest run",
    "runtime_warn_last7": "Slow runs this week",
    "freshness_lag_hours": "Data arrived late",
    "rows_vs_expected_ratio": "Fewer rows than expected",
}


def features(df):
    """Same features as retrain_weekly.build(), but keeps the latest day (the one we forecast from)."""
    d = df.copy()
    d["run_date"] = _parse_run_dates(d["run_date"])
    d = (d.sort_values(["run_date", "start_time"])
          .drop_duplicates("run_date", keep="last").reset_index(drop=True))
    ft, wr = d["failure_type"].fillna(""), d["warning_reason"].fillna("")
    d["is_fail"] = (d["overall_status"].astype(str).str.upper() == "FAIL").astype(int)
    d["dq_fail"] = (ft == "DATA_QUALITY_FAILURE").astype(int)
    d["sla_fail"] = (ft == "API_SLA_BREACH").astype(int)
    d["runtime_warn"] = wr.str.contains("HIGH_RUNTIME").astype(int)

    F = pd.DataFrame(index=d.index)
    for c in ["drift_psi_mean", "drift_psi_max", "max_hourly_jump", "max_stagnation_run",
              "invalid_value_count", "freshness_lag_hours", "rows_vs_expected_ratio",
              "hazard_exceed_count", "duration_seconds", "duration_vs_baseline",
              "api_latency_mean", "api_latency_vs_baseline", "api_latency_roll7_std"]:
        F[c] = pd.to_numeric(d[c], errors="coerce")
    for c in ["drift_psi_mean", "max_hourly_jump"]:
        F[f"{c}_roll7"] = pd.to_numeric(d[c], errors="coerce").rolling(7, min_periods=1).mean()
    F["runtime_warn_last7"] = d["runtime_warn"].rolling(7, min_periods=1).sum()
    F["dq_fail_today"] = d["dq_fail"]
    F["sla_fail_today"] = d["sla_fail"]
    F["fails_last7"] = d["is_fail"].rolling(7, min_periods=1).sum()
    last = d["run_date"].where(d["is_fail"] == 1).ffill()
    F["days_since_fail"] = (d["run_date"] - last).dt.days.fillna(365).clip(upper=365)
    m = d["run_date"].dt.month
    F["month_sin"] = np.sin(2 * np.pi * m / 12)
    F["month_cos"] = np.cos(2 * np.pi * m / 12)
    return d, F


def num(v, nd=3):
    return None if v is None or pd.isna(v) else round(float(v), nd)


def build_pipeline(p, model, cols, med, outlook):
    cfg = yaml.safe_load((HERE / p["config"]).read_text(encoding="utf-8"))
    log = HERE / cfg["logging"]["directory"] / "pipeline_runs.csv"
    raw = pd.read_csv(log)
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise ValueError(f"{p['name']}: run log is missing columns {missing}")
    expected = cfg.get("pipeline", {}).get("expected_records_per_day", 24)

    d, F = features(raw)
    X = F.reindex(columns=cols).fillna(pd.Series(med))
    risk = model.predict_proba(X)[:, 1]
    # 3-day outlook: risk that the run for day t+h fails (h = 2, 3), same features
    later = {h: m.predict_proba(F.reindex(columns=c).fillna(pd.Series(md)))[:, 1]
             for h, (m, c, md) in outlook.items()}

    status = np.where(d["overall_status"].astype(str).str.upper() == "FAIL", "F",
                      np.where(d["warning_status"].fillna("NONE").astype(str).str.upper() == "WARNING", "W", "S"))

    # Reasons: for each recent day, which features push the risk up most
    # (replace one feature at a time with its typical value and see how much the risk drops).
    n = min(HISTORY_DAYS, len(d))
    Xt = X.iloc[-n:].reset_index(drop=True)
    batch = []
    for c in cols:
        x2 = Xt.copy()
        x2[c] = med[c]
        batch.append(x2)
    alt = model.predict_proba(pd.concat(batch, ignore_index=True))[:, 1].reshape(len(cols), n)
    effect = risk[-n:][None, :] - alt

    rows = pd.to_numeric(d["rows_processed"], errors="coerce")
    missing_pct = (100 - rows / expected * 100).clip(lower=0)
    sig_cols = [missing_pct,
                pd.to_numeric(d["drift_psi_mean"], errors="coerce"),
                pd.to_numeric(d["api_latency_mean"], errors="coerce"),
                pd.to_numeric(d["max_hourly_jump"], errors="coerce")]
    norm = [[0.0, 4.0]] + [[num(np.nanpercentile(s, 50)), num(np.nanpercentile(s, 90))] for s in sig_cols[1:]]

    days, off = [], len(d) - n
    for i in range(n):
        j = off + i
        ups = [k for k in np.argsort(-effect[:, i]) if effect[k, i] > 0.002][:3]
        why = []
        for k in ups:
            w = REASON.get(cols[k], cols[k].replace("_", " "))
            if w not in why:
                why.append(w)
        ft = d["failure_type"].iloc[j]
        days.append({
            "d": d["run_date"].iloc[j].date().isoformat(),
            "s": str(status[j]),
            "t": ("slow" if ft == "API_SLA_BREACH" else "bad") if status[j] == "F" else "",
            "p": num(risk[j]),
            **{f"p{h}": num(later[h][j]) for h in later},
            "rows": num(rows.iloc[j], 0),
            "sig": [num(s.iloc[j]) for s in sig_cols],
            "why": why,
        })

    dq_failures = int(d["dq_fail"].sum())
    return {
        **{k: p[k] for k in ("id", "name", "source", "table", "owner")},
        "real": True,
        "lowconf": dq_failures < MIN_FAILURES_CONFIDENT,
        "dq_failures": dq_failures,
        "latest_dq_failure": bool(d["dq_fail"].iloc[-1]),
        "n_total": int(len(d)),
        "fail_total": int((status == "F").sum()),
        "fail_before": int((status[:off] == "F").sum()),
        "norm": norm,
        "days": days,
    }


def pm25_forecast(root, day, dq_failure):
    """Freeze the research rule at issuance, including reasons for abstaining."""
    cutoff = 44.1
    if dq_failure:
        return {"pm25_status": "preceding_dq_failure"}
    try:
        jump = largest_jump(root, day)
    except (ValueError, OSError) as exc:
        print(f"Delhi PM2.5 comparison unavailable for {day}: {exc}")
        return {"pm25_status": "invalid_hourly_data"}
    if pd.isna(jump):
        return {"pm25_status": "missing_hourly_data"}
    return {"pm25_status": "issued", "pm25_jump": jump,
            "pm25_cutoff": cutoff, "pm25_alert": "1" if jump >= cutoff else "0"}


def log_forecasts(pipes, threshold, horizons):
    """Keep every forecast exactly as made: one row per pipeline, data day and days-ahead.
    days_ahead 1 = next run (alerts use this one); 2 and 3 = outlook."""
    path = HERE / "outputs" / "forecast_log.csv"
    cols = ["made_from", "days_ahead", "for_date", "pipeline", "risk", "alert", "logged_at"]
    cols += ["pm25_status", "pm25_jump", "pm25_cutoff", "pm25_alert"]
    cols += ["run_event", "run_id"]  # how this forecast was issued (schedule, workflow_dispatch, local)
    log = pd.read_csv(path, dtype=str, keep_default_na=False) if path.is_file() else pd.DataFrame(columns=cols)
    for c in ("run_event", "run_id"):
        if c not in log.columns:
            log[c] = ""  # rows written before these fields existed
    if "days_ahead" not in log.columns:
        log["days_ahead"] = 1  # rows written before the outlook existed
    log["days_ahead"] = log["days_ahead"].replace("", "1").fillna(1).astype(int)
    new = []
    for p in pipes:
        last = p["days"][-1]
        for h in (1,) + tuple(horizons):
            key = "p" if h == 1 else f"p{h}"
            done = ((log["pipeline"] == p["id"]) & (log["made_from"] == last["d"]) & (log["days_ahead"] == h)).any()
            if done or last.get(key) is None:
                continue  # already logged; never overwrite a forecast
            for_date = (dt.date.fromisoformat(last["d"]) + dt.timedelta(days=h)).isoformat()
            comparison = {}
            if p["id"] == "delhi" and h == 1:
                comparison = pm25_forecast(HERE, last["d"], p["latest_dq_failure"])
            now = dt.datetime.now(IST).isoformat(timespec="microseconds")
            new.append({**comparison, "made_from": last["d"], "days_ahead": h, "for_date": for_date, "pipeline": p["id"],
                        "risk": last[key], "alert": int(h == 1 and last[key] >= threshold), "logged_at": now,
                        "run_event": os.environ.get("GITHUB_EVENT_NAME", "local"),
                        "run_id": os.environ.get("GITHUB_RUN_ID", "")})
    if new:
        log = pd.concat([log, pd.DataFrame(new)], ignore_index=True)[cols]
        log.to_csv(path, index=False)
    # Use the logged (as-made) forecast wherever one exists.
    for p in pipes:
        mine = log[log["pipeline"] == p["id"]]
        for h in (1,) + tuple(horizons):
            key = "p" if h == 1 else f"p{h}"
            made = mine[mine["days_ahead"] == h].set_index("made_from")["risk"].to_dict()
            for day in p["days"]:
                if day["d"] in made:
                    day[key] = round(float(made[day["d"]]), 3)
                    if h == 1:
                        day["logged"] = True
    return len(new)


LUCKNOW = {"id": "lucknow", "name": "air_quality_lucknow", "table": "logs/lucknow_runs",
           "source": "Open-Meteo air-quality API, Lucknow", "owner": "DPFP research",
           "config": "config/config_lucknow.yaml"}
LUCKNOW_THRESHOLD = 0.1163220089075838


def log_lucknow():
    """Issue the fixed Delhi model's next-run prediction on the newest Lucknow day."""
    path = HERE / LUCKNOW["table"] / "pipeline_runs.csv"
    if not path.exists():
        return 0
    raw = pd.read_csv(path)
    if raw.empty:
        return 0
    days, matrix = features(raw)
    available = pd.to_datetime(days.iloc[-1].get("outcome_observed_at"), utc=True, errors="coerce")
    if pd.isna(available) or available > pd.Timestamp.now(tz="UTC"):
        return 0
    art = joblib.load(HERE / "research/frozen/delhi.joblib")
    inputs = matrix.loc[matrix.index[-1:], art["features"]].fillna(pd.Series(art["medians"]))
    risk = float(art["model"].predict_proba(inputs)[0, 1])
    day = {"d": days.iloc[-1]["run_date"].date().isoformat(), "p": risk}
    return log_forecasts([{**LUCKNOW, "days": [day]}], LUCKNOW_THRESHOLD, ())


def lucknow_dashboard():
    """Publish only as-issued risks for the transfer study, on their own dates."""
    pipe = {**LUCKNOW, "real": True, "lowconf": True, "n_total": 0, "dq_failures": 0,
            "fail_total": 0, "fail_before": 0, "norm": [[None, None]] * 4, "days": [],
            "threshold": LUCKNOW_THRESHOLD}
    path = HERE / LUCKNOW["table"] / "pipeline_runs.csv"
    if not path.exists() or pd.read_csv(path, nrows=1).empty:
        return pipe
    art = joblib.load(HERE / "research/frozen/delhi.joblib")
    pipe.update(build_pipeline(LUCKNOW, art["model"], art["features"], art["medians"], {}))
    log = pd.read_csv(HERE / "outputs/forecast_log.csv")
    issued = log.loc[log.pipeline.eq("lucknow") & log.days_ahead.eq(1)].set_index("made_from")
    pipe["days"] = [{**day, "p": float(issued.at[day["d"], "risk"]), "logged": True}
                    for day in pipe["days"] if day["d"] in issued.index]
    return pipe


def main():
    art = joblib.load(HERE / "outputs" / "dpfp_model.joblib")
    model, cols, med = art["model"], art["features"], art["medians"]
    meta = json.loads((HERE / "outputs" / "dpfp_model_meta.json").read_text(encoding="utf-8"))
    threshold = float(meta["threshold"])

    stamp = f"{art.get('trained_on')}|{art.get('n_rows')}"
    horizon_scores = horizon_models.ensure(features, cols, stamp)
    outlook = {}
    for h in horizon_models.HORIZONS:
        a = joblib.load(horizon_models.model_path(h))
        outlook[h] = (a["model"], a["features"], a["medians"])

    pipes = [build_pipeline(p, model, cols, med, outlook) for p in PIPELINES]
    added = log_forecasts(pipes, threshold, outlook)
    added += log_lucknow()
    audit_pipelines = list(PIPELINES)
    if (HERE / LUCKNOW["table"] / "pipeline_runs.csv").exists():
        audit_pipelines.append(LUCKNOW)
    write_evaluation(HERE, audit_pipelines)

    # Align every pipeline to the same dates (the dashboard replays them together).
    common = sorted(set.intersection(*[{x["d"] for x in p["days"]} for p in pipes]))
    for p in pipes:
        p["days"] = [x for x in p["days"] if x["d"] in set(common)]

    perf = pd.read_csv(HERE / "outputs" / "performance_history.csv").tail(12)
    data = {
        "threshold": threshold,
        "built_at": dt.datetime.now(IST).isoformat(timespec="minutes"),  # kept if nothing changed (below)
        "data_through": common[-1],
        "model_trained": art.get("trained_on", meta.get("train_period", ["?"])[-1]),
        "required_columns": REQUIRED_COLUMNS,
        "horizon_scores": horizon_scores,
        "performance": json.loads(perf.to_json(orient="records")),
        "pipelines": [*pipes, lucknow_dashboard()],
    }
    OUT.mkdir(exist_ok=True)
    # Nothing new since the last build (e.g. the 11:00 backup run after a good 08:00 run)?
    # Keep the old build time so the files come out identical and no commit is made.
    try:
        old = json.loads((OUT / "data.json").read_text(encoding="utf-8"))
        if {k: v for k, v in old.items() if k != "built_at"} == \
                json.loads(json.dumps({k: v for k, v in data.items() if k != "built_at"})):
            data["built_at"] = old["built_at"]
    except Exception:
        pass
    blob = json.dumps(data, separators=(",", ":"))
    (OUT / "data.json").write_text(blob, encoding="utf-8")
    page = (OUT / "template.html").read_text(encoding="utf-8").replace("__DATA__", blob.replace("</", "<\\/"))
    (OUT / "index.html").write_text(page, encoding="utf-8")
    print(f"Dashboard built: {len(pipes)} pipelines, data through {common[-1]}, "
          f"{added} new forecast(s) logged -> dashboard/index.html")


if __name__ == "__main__":
    main()
