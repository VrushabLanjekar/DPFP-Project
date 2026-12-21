"""Prospective results using only eligible forecasts (read-only inputs).

  python research/live_eligibility.py [--refresh-runs]

A one-day forecast is eligible when all of these hold:
  1. it was issued by a scheduled GitHub Actions run (event "schedule"),
  2. the run that executed the target day was also a scheduled run,
  3. neither run was a catch-up run (a run that processed more than one day for that pipeline),
  4. its inputs were available before issue and it was issued before the target run started,
  5. the target date lies in the analysis window [START, END].
The same rule applies to every city and to both models:
  dashboard  outputs/forecast_log.csv (weekly-retrained model; frozen PSI forest for Lucknow), threshold as logged
  corrected  outputs/corrected_forecast_log.csv (frozen corrected forest, threshold about 0.136236)

Issuing runs are read from the run_event column when present, otherwise matched by time to
research/results/workflow_runs.csv (refresh it with --refresh-runs; public API, no token needed).
Writes research/results/live_eligible_rows.csv and research/results/live_eligible_summary.csv.
"""
import csv
import json
import math
import sys
import urllib.request
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
RESULTS = HERE / "research/results"
RUNS = RESULTS / "workflow_runs.csv"
START = "2026-12-10"  # first scheduled run after the 18 Nov - 10 Dec gap
END = "2027-02-28"    # PROPOSED fixed end of the live window: confirm before reading any results
PIPELINES = {"delhi": "logs/delhi_runs", "pune": "logs/api_runs", "lucknow": "logs/lucknow_runs"}
LOGS = {"dashboard": "outputs/forecast_log.csv", "corrected": "outputs/corrected_forecast_log.csv"}
API = "https://api.github.com/repos/VrushabLanjekar/DPFP-Project/actions/workflows/daily.yml/runs?per_page=100&page={}"
SLACK = timedelta(minutes=2)


def instant(value):
    try:
        t = datetime.fromisoformat((value or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.utcoffset() is not None else None


def refresh_runs():
    rows, page = [], 1
    while True:
        with urllib.request.urlopen(API.format(page), timeout=30) as r:
            batch = json.load(r)["workflow_runs"]
        rows += [{"run_id": x["id"], "run_number": x["run_number"], "event": x["event"],
                  "started_at": x["run_started_at"], "updated_at": x["updated_at"],
                  "conclusion": x["conclusion"]} for x in batch]
        if len(batch) < 100:
            break
        page += 1
    RESULTS.mkdir(parents=True, exist_ok=True)
    with RUNS.open("w", newline="") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: r["run_number"]))
    print(f"saved {len(rows)} workflow runs to {RUNS.relative_to(HERE)}")


def load_runs():
    with RUNS.open(newline="") as f:
        return [{**r, "start": instant(r["started_at"]), "end": instant(r["updated_at"])} for r in csv.DictReader(f)]


def run_at(runs, t):
    if t is None:
        return None
    hits = [r for r in runs if r["start"] - SLACK <= t <= r["end"] + SLACK]
    return hits[0] if len(hits) == 1 else None


def wilson(k, n, z=1.96):
    if n == 0:
        return ("", "")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(max(0, centre - half), 3), round(min(1, centre + half), 3))


def main():
    if "--refresh-runs" in sys.argv or not RUNS.is_file():
        refresh_runs()
    runs = load_runs()
    history, per_run = {}, defaultdict(lambda: defaultdict(int))
    for pipe, table in PIPELINES.items():
        days = {}
        with (HERE / table / "pipeline_runs.csv").open(newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                days[r["run_date"]] = r  # last row of a date wins, as in the pipeline
        history[pipe] = days
        for r in days.values():
            run = run_at(runs, instant(r.get("execution_started_at")))
            if run:
                per_run[pipe][run["run_id"]] += 1
    out = []
    for model, path in LOGS.items():
        if not (HERE / path).is_file():
            continue
        with (HERE / path).open(newline="", encoding="utf-8-sig") as f:
            rows = [r for r in csv.DictReader(f) if (r.get("days_ahead") or "1") == "1"]
        for r in rows:
            pipe, day = r["pipeline"], r["for_date"]
            if pipe not in history or not START <= day <= END:
                continue
            row = {"model": model, "pipeline": pipe, "made_from": r["made_from"], "for_date": day,
                   "risk": r["risk"], "alert": r["alert"], "logged_at": r["logged_at"], "reason": ""}
            issued = instant(r["logged_at"])
            source, target = history[pipe].get(r["made_from"]), history[pipe].get(day)
            issue_run = run_at(runs, issued)
            event = r.get("run_event") or (issue_run or {}).get("event", "unknown")
            target_run = run_at(runs, instant((target or {}).get("execution_started_at")))
            if target is None:
                row["reason"] = "pending"
            elif event != "schedule":
                row["reason"] = f"issued by {event}"
            elif target_run is None or target_run["event"] != "schedule":
                row["reason"] = "target not run by schedule"
            elif issue_run and per_run[pipe][issue_run["run_id"]] > 1:
                row["reason"] = "issued by catch-up run"
            elif per_run[pipe][target_run["run_id"]] > 1:
                row["reason"] = "target in catch-up run"
            elif source is None or instant(source.get("outcome_observed_at")) is None or issued < instant(source["outcome_observed_at"]):
                row["reason"] = "inputs not available at issue"
            elif issued >= instant(target["execution_started_at"]):
                row["reason"] = "issued after target started"
            else:
                row["reason"] = "eligible"
                row["failure"] = int(target["failure_type"].strip() == "DATA_QUALITY_FAILURE")
                row["lead_hours"] = round((instant(target["execution_started_at"]) - issued).total_seconds() / 3600, 2)
            out.append(row)
    RESULTS.mkdir(parents=True, exist_ok=True)
    keys = ["model", "pipeline", "made_from", "for_date", "risk", "alert", "logged_at", "reason", "failure", "lead_hours"]
    with (RESULTS / "live_eligible_rows.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(out)
    summary = []
    for model in LOGS:
        for pipe in PIPELINES:
            e = [r for r in out if r["model"] == model and r["pipeline"] == pipe and r["reason"] == "eligible"]
            if not any(r["model"] == model and r["pipeline"] == pipe for r in out):
                continue
            fails = sum(r["failure"] for r in e)
            alerts = sum(r["alert"] == "1" for r in e)
            caught = sum(r["failure"] and r["alert"] == "1" for r in e)
            summary.append({"model": model, "pipeline": pipe, "window": f"{START}..{END}",
                            "eligible": len(e), "excluded": sum(r["model"] == model and r["pipeline"] == pipe and r["reason"] not in ("eligible", "pending") for r in out),
                            "failures": fails, "alerts": alerts, "caught": caught, "false_alarms": alerts - caught,
                            "recall": round(caught / fails, 3) if fails else "", "recall_95ci": wilson(caught, fails),
                            "precision": round(caught / alerts, 3) if alerts else "", "precision_95ci": wilson(caught, alerts)})
    with (RESULTS / "live_eligible_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, summary[0].keys())
        w.writeheader()
        w.writerows(summary)
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
