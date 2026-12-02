"""Compare today's within-day PM2.5 jump with the frozen forest on Delhi onset days.

Usage: python research/pm25_onsets.py PROJECT RESULTS
First run chronological_validation.py with the desired end date.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def largest_jump(root, day):
    path = root / "data" / "processed_delhi" / f"processed_{day}.csv"
    if not path.exists():
        return np.nan
    hourly = pd.read_csv(path, usecols=["From Date", "PM2.5"])
    hourly["time"] = pd.to_datetime(hourly["From Date"])
    hourly = hourly.sort_values("time")
    if hourly.time.duplicated().any() or not hourly.time.dt.date.eq(pd.Timestamp(day).date()).all():
        raise ValueError(f"Unexpected hourly timestamps in {path}")
    levels = pd.to_numeric(hourly["PM2.5"], errors="coerce").replace([np.inf, -np.inf], np.nan)
    adjacent = hourly.time.diff().eq(pd.Timedelta(hours=1))
    return levels.diff().abs().where(adjacent).round(6).max()


def main(root, results):
    scores = pd.read_csv(results / "daily_scores.csv")
    days = scores[scores.split.ne("train") & scores.persistence.eq(0)].copy()
    days["jump"] = [largest_jump(root, day) for day in days.feature_date]
    threshold = pd.read_csv(results / "comparison.csv").set_index("model").at["Chronological_no_PSI", "threshold"]
    days["forest_alert"] = days.Chronological_no_PSI.ge(threshold)
    validation = days[days.split.eq("validation") & days.jump.notna()]
    if validation.empty:
        raise ValueError("No validation days with usable hourly data")
    budget = int(validation.forest_alert.sum())
    # Choose the most inclusive cutoff within budget. Equal jumps receive equal decisions.
    counts = validation.jump.value_counts().sort_index(ascending=False).cumsum()
    cutoff = counts[counts.le(budget)].index.min() if counts.le(budget).any() else np.inf
    days["jump_alert"] = days.jump.ge(cutoff)
    rows = []
    for split, group in days.groupby("split", sort=False):
        paired = group.dropna(subset=["jump"])
        for rule in ("forest_alert", "jump_alert"):
            alert = paired[rule]
            failure = paired.outcome.eq(1)
            rows.append(dict(split=split, method=rule, cutoff=threshold if rule=="forest_alert" else cutoff,
                             eligible=len(group), paired=len(paired), new_failures=int(failure.sum()),
                             alerts=int(alert.sum()), caught=int((alert & failure).sum()),
                             false_alerts=int((alert & ~failure).sum())))
    table = pd.DataFrame(rows)
    table.to_csv(results / "pm25_onset_comparison.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    main(args.project, args.results)
