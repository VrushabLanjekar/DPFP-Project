"""Summarize new and repeated DQ failures from chronological_validation.py outputs."""
import argparse
from pathlib import Path

import pandas as pd


def summarize(directory):
    scores = pd.read_csv(directory / "daily_scores.csv")
    settings = pd.read_csv(directory / "comparison.csv").set_index("model")
    test = scores.loc[scores["split"].eq("test")].copy()
    dates = pd.to_datetime(test["target_date"])
    if test.empty or not dates.sub(pd.to_datetime(test["feature_date"])).eq(pd.Timedelta(days=1)).all():
        raise ValueError("Expected one-day-ahead test forecasts")
    if dates.duplicated().any() or not test[["outcome", "persistence"]].isin([0, 1]).all().all():
        raise ValueError("Expected distinct test dates and binary DQ indicators")

    rows = []
    for model in ["Persistence", "Chronological_no_PSI"]:
        threshold = settings.loc[model, "threshold"]
        alert = test[model].ge(threshold)
        if int(alert.sum()) != settings.loc[model, "test_alerts"]:
            raise ValueError(f"Threshold does not reproduce the recorded alert count for {model}")
        for prior, group in [(0, "After a day without DQ failure"), (1, "After a DQ failure")]:
            mask = test["persistence"].eq(prior)
            failures = mask & test["outcome"].eq(1)
            rows.append(dict(model=model, preceding_day=group, days=int(mask.sum()),
                             failures=int(failures.sum()), caught=int((alert & failures).sum()),
                             missed=int((~alert & failures).sum()),
                             false_alerts=int((alert & mask & ~failures).sum())))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_directory", type=Path)
    directory = parser.parse_args().results_directory
    result = summarize(directory)
    result.to_csv(directory / "failure_onsets.csv", index=False)
    print(result.to_string(index=False))
