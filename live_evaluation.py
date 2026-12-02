"""Audit one-day forecasts against recorded execution times (read-only inputs)."""
import csv
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta

FIELDS = ["pipeline", "made_from", "for_date", "risk", "alert", "logged_at",
          "source_observed_at", "target_started_at", "target_observed_at",
          "hours_before_start", "status", "dq_failure", "classification",
          "pm25_status", "pm25_jump", "pm25_cutoff", "pm25_alert", "pm25_classification"]


def instant(value):
    try:
        stamp = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return stamp if stamp.utcoffset() is not None else None


def audit(row, runs):
    source = runs.get(row["made_from"], [])
    target = runs.get(row["for_date"], [])
    if date.fromisoformat(row["for_date"]) - date.fromisoformat(row["made_from"]) != timedelta(days=1):
        return "invalid_horizon"
    if len(target) > 1 or len(source) > 1:
        return "ambiguous_run"
    if source:
        row["source_observed_at"] = source[0].get("outcome_observed_at", "")
    if not target:
        return "pending"
    run = target[0]
    row["target_started_at"] = run.get("execution_started_at", "")
    row["target_observed_at"] = run.get("outcome_observed_at", "")
    issued, available, started, observed = (
        instant(row.get(key)) for key in
        ("logged_at", "source_observed_at", "target_started_at", "target_observed_at")
    )
    if None in (issued, available, started, observed):
        return "unverified_time"
    if issued < available or observed < started:
        return "inconsistent_time"
    if issued >= started:
        return "late"
    row["hours_before_start"] = round((started - issued).total_seconds() / 3600, 6)
    status = run["overall_status"].strip().upper()
    failure_type = run["failure_type"].strip()
    if status not in ("SUCCESS", "FAIL") or (status == "FAIL" and not failure_type):
        return "unverified_outcome"
    actual = int(failure_type == "DATA_QUALITY_FAILURE")
    if actual and status != "FAIL":
        return "unverified_outcome"
    alert = row["alert"]
    if alert not in ("0", "1"):
        return "invalid_alert"
    row["dq_failure"] = actual
    labels = {("1", 1): "TP", ("1", 0): "FP", ("0", 1): "FN", ("0", 0): "TN"}
    row["classification"] = labels[alert, actual]
    if row.get("pm25_status") == "issued" and row.get("pm25_alert") in ("0", "1"):
        row["pm25_classification"] = labels[row["pm25_alert"], actual]
    return "scored"


def write_evaluation(root, pipelines):
    runs = {}
    for pipe in pipelines:
        by_day = defaultdict(list)
        with (root / pipe["table"] / "pipeline_runs.csv").open(newline="", encoding="utf-8-sig") as stream:
            for run in csv.DictReader(stream):
                day = run["run_date"].strip()
                if day[2:3] in ("/", "-"):
                    separator = day[2]
                    day = datetime.strptime(day, f"%d{separator}%m{separator}%Y").date().isoformat()
                by_day[day].append(run)
        runs[pipe["id"]] = by_day
    output = root / "outputs"
    with (output / "forecast_log.csv").open(newline="", encoding="utf-8-sig") as stream:
        forecasts = [r for r in csv.DictReader(stream) if (r.get("days_ahead") or "1") == "1"]
    keys = Counter((r["pipeline"], r["for_date"]) for r in forecasts)
    path = output / "live_forecast_evaluation.csv"
    temp = path.with_suffix(".tmp")
    counts = Counter()
    with temp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, FIELDS)
        writer.writeheader()
        for forecast in forecasts:
            row = {k: forecast[k] for k in FIELDS[:6]}
            for field in ("pm25_status", "pm25_jump", "pm25_cutoff", "pm25_alert"):
                row[field] = forecast.get(field, "")
            key = row["pipeline"], row["for_date"]
            if keys[key] > 1:
                status = "duplicate_forecast"
            elif row["pipeline"] not in runs:
                status = "unknown_pipeline"
            else:
                status = audit(row, runs[row["pipeline"]])
            row["status"] = status
            counts[row.get("classification", status)] += 1
            writer.writerow(row)
    temp.replace(path)
    print("Live next-run evaluation:", dict(counts))
