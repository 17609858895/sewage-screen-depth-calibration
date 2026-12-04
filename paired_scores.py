"""Country-block paired probability-score contrasts from two predictions on the same rows."""
import argparse
import json
import numpy as np
import pandas as pd


def paired_scores(block, observed, reference, comparator, draws=4000, seed=20261204):
    data = pd.DataFrame(dict(block=block, observed=observed, reference=reference, comparator=comparator))
    if data.empty or data.isna().any().any() or not data.observed.isin([0, 1]).all():
        raise ValueError("Supply complete matched observations and binary outcomes.")
    values = data[["reference", "comparator"]].to_numpy(dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any() or draws <= 0:
        raise ValueError("Use finite probabilities in [0, 1] and a positive number of draws.")
    p = np.clip(values, 1e-6, 1-1e-6)
    y = data.observed.to_numpy()[:, None]
    codes, groups = pd.factorize(data.block, sort=True)
    size = np.bincount(codes)
    rng = np.random.default_rng(seed)
    boot = rng.multinomial(len(groups), np.full(len(groups), 1/len(groups)), size=draws)
    denominator = boot @ size
    output = {}
    for key, loss in (("logloss", -(y*np.log(p) + (1-y)*np.log1p(-p))), ("brier", (y-p)**2)):
        difference = loss[:, 0] - loss[:, 1]
        totals = np.bincount(codes, weights=difference)
        low, high = np.quantile((boot @ totals)/denominator, [.025, .975])
        output.update({key: float(difference.mean()), key+"_lo": float(low), key+"_hi": float(high)})
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", help="CSV with block, observed, reference, comparator; each row is shared.")
    args = parser.parse_args()
    frame = pd.read_csv(args.predictions, dtype={"block": str})
    print(json.dumps(paired_scores(**{k: frame[k] for k in ("block","observed","reference","comparator")}), indent=2))
