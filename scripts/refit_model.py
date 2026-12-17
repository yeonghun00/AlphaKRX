#!/usr/bin/env python3
"""Refit a run's model for a new year exactly as its backtest trained each yearly fold.

Reads the parameters, features and target from runs/<run>/research_run.json, trains on the
`train_years` calendar years before --year (last year = early-stopping validation, purged and
embargoed against the first session of --year), and writes runs/<run>/model.pkl. The previous
model is kept once as model_<year-1>.pkl.

    python3 scripts/refit_model.py --run alpha1_deadline --year 2027   # on 2027-01-04, after the update
"""
import argparse
import json
import shutil
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ml.backtest.sessions import purged_training, sessions  # noqa: E402


def refit(run, year, end, out=None):
    from ml.features import FeatureEngineer
    from ml.models import get_model_class

    record = json.loads((ROOT / "runs" / run / "research_run.json").read_text())
    p, features, target = record["parameters"], record["features"], record["target"]
    start = f"{year - p['train_years']}0101"
    fe = FeatureEngineer(p["db"], p["filing_availability"])
    df = fe.prepare_ml_data(start_date=start, end_date=end, target_horizon=p["horizon"],
                            min_market_cap=p["min_market_cap"], max_market_cap=p["max_market_cap"],
                            use_cache=False)
    calendar = sessions(start, f"{year}1231")
    test_start = calendar[calendar >= f"{year}0101"][0]
    train = df[df.date.str[:4].astype(int).between(year - p["train_years"], year - 1)]
    sub_train, val = purged_training(train, test_start, calendar, p["embargo_days"], target)

    model = get_model_class(p["model"])(feature_cols=features, target_col=target, time_decay=p["time_decay"])
    params = model.BEST_PARAMS.copy()
    params.update(n_jobs=p["model_jobs"], learning_rate=p["learning_rate"], n_estimators=p["n_estimators"])
    model.patience = p["patience"]
    if hasattr(model, "n_seeds"):
        model.n_seeds = max(1, int(p["n_seeds"]))
    model.train(sub_train, val, params=params)
    model.metadata = {
        "min_market_cap": p["min_market_cap"], "max_market_cap": p["max_market_cap"],
        "horizon": p["horizon"], "top_n": p["top_n"],
        "sector_neutral_score": p["sector_neutral_score"] and not p["no_sector_neutral"],
        "min_daily_value": p["min_daily_value"], "backtest_end": end, "first_signal_date": test_start,
    }
    target_path = Path(out) if out else ROOT / "runs" / run / "model.pkl"
    if not out:
        previous = target_path.with_name(f"model_{year - 1}.pkl")
        if target_path.exists() and not previous.exists():
            shutil.copy2(target_path, previous)
    model.save(str(target_path))
    print(f"[Refit] {run} for {year}: trained on {len(sub_train):,} rows, validated on "
          f"{0 if val is None else len(val):,}, saved {target_path}")
    return model


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--year", type=int, required=True, help="Year the model will trade")
    ap.add_argument("--end", default=date.today().strftime("%Y%m%d"), help="Last data date")
    ap.add_argument("--out", default=None, help="Write here instead of runs/<run>/model.pkl")
    args = ap.parse_args()
    refit(args.run, args.year, args.end, args.out)


if __name__ == "__main__":
    main()
