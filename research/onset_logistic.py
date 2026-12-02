"""Run after chronological_validation.py PROJECT RESULTS 2026-11-30.

Compare a new-onset logistic regression with the published forest and jump rule.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pm25_onsets import largest_jump


def compare(project, results):
    scores = pd.read_csv(results / "daily_scores.csv")
    features = pd.read_csv(results / "chronological_delhi_features.csv")
    inputs = ["jump", "fails_last7", "month_sin", "month_cos"]
    days = scores[scores.persistence.eq(0)].merge(
        features[["run_date", *inputs[1:]]], left_on="feature_date",
        right_on="run_date", validate="one_to_one",
    )
    days["jump"] = [largest_jump(project, day) for day in days.feature_date]
    days = days.dropna(subset=inputs).copy()
    train = days.split.eq("train")
    val = days.split.eq("validation")
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=1000))
    model.fit(days.loc[train, inputs], days.loc[train, "outcome"])
    days["logistic"] = model.predict_proba(days[inputs])[:, 1]
    thresholds = pd.read_csv(results / "comparison.csv").set_index("model")
    forest_cutoff = thresholds.at["Chronological_no_PSI", "threshold"]
    budget = days.loc[val, "Chronological_no_PSI"].ge(forest_cutoff).sum()
    rows = []
    for name, column in [("Forest", "Chronological_no_PSI"), ("PM2.5 rule", "jump"), ("Logistic regression", "logistic")]:
        counts = days.loc[val, column].value_counts().sort_index(ascending=False).cumsum()
        cutoff = forest_cutoff if name == "Forest" else counts[counts.le(budget)].index.min()
        cutoff = np.inf if pd.isna(cutoff) else cutoff
        for split, subset in days[~train].groupby("split", sort=False):
            alert = subset[column].ge(cutoff)
            event = subset.outcome.eq(1)
            rows.append(dict(split=split, model=name, cutoff=cutoff, days=len(subset),
                             failures=int(event.sum()), caught=int((alert & event).sum()),
                             false_alerts=int((alert & ~event).sum())))
    result = pd.DataFrame(rows)
    result.to_csv(results / "onset_logistic_comparison.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    compare(args.project, args.results)
