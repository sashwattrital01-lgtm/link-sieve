"""Fixed-template sensitivity analysis with paired, domain-cluster bootstrap intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def matching_template(frame: pd.DataFrame) -> np.ndarray:
    """The eligibility rule never uses scores, labels or domain identity."""
    return (
        frame["scheme"].eq("https")
        & frame["has_www_prefix"].eq(1)
        & frame["path_depth"].eq(0)
        & frame["query_length"].eq(0)
        & frame["fragment_length"].eq(0)
        & frame["has_explicit_port"].eq(0)
        & frame["host_kind"].eq("domain")
    ).to_numpy(dtype=bool)


def audit_template(
    frame: pd.DataFrame, truth: np.ndarray, scores: dict[str, np.ndarray], replicates: int = 400
) -> dict:
    """Condition on the fitted models. Keep whole domains together in each draw."""
    mask = matching_template(frame)
    y = truth[mask].astype(int)
    group_index, groups = pd.factorize(frame.loc[mask, "group_key"], sort=True)
    models = {k: np.asarray(v)[mask] for k, v in scores.items()}
    result = {
        "rows": len(y),
        "domains": len(groups),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "prevalence": float(y.mean()) if len(y) else None,
        "replicates": replicates,
        "valid_draws": 0,
        "seed": 218,
        "estimates": {},
    }
    if len(np.unique(y)) < 2:
        return result
    rng = np.random.default_rng(result["seed"])
    samples = {k: [] for k in models}
    for _ in range(replicates):
        draws = rng.integers(len(groups), size=len(groups))
        weights = np.bincount(draws, minlength=len(groups))[group_index]
        if not 0 < weights @ y < weights.sum():
            continue
        result["valid_draws"] += 1
        for model, values in models.items():
            samples[model].append(float(average_precision_score(y, values, sample_weight=weights)))

    def estimate(point, draws):
        bounds = np.percentile(draws, [2.5, 97.5]).tolist() if draws else [None, None]
        return {"value": float(point), "low": bounds[0], "high": bounds[1]}

    ap = {k: average_precision_score(y, values) for k, values in models.items()}
    for k in models:
        result["estimates"][k] = estimate(ap[k], samples[k])
    result["paired_delta"] = estimate(
        ap["hist_gbdt"] - ap["logreg"],
        np.subtract(samples["hist_gbdt"], samples["logreg"]).tolist(),
    )
    return result
