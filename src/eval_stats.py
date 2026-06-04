from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MetricSummary:
    metric: str
    mean: float
    std: float
    ci95_low: float
    ci95_high: float
    n_runs: int


def bootstrap_mean_ci(
    values: Iterable[float],
    *,
    bootstrap_samples: int = 2000,
    ci: float = 95.0,
    rng_seed: int = 42,
) -> tuple[float, float]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return float("nan"), float("nan")

    if arr.size == 1:
        v = float(arr[0])
        return v, v

    rng = np.random.default_rng(rng_seed)
    samples = rng.choice(arr, size=(bootstrap_samples, arr.size), replace=True)
    means = samples.mean(axis=1)

    alpha = 100.0 - ci
    low = float(np.percentile(means, alpha / 2.0))
    high = float(np.percentile(means, 100.0 - (alpha / 2.0)))
    return low, high


def summarize_metric(
    values: Iterable[float],
    *,
    metric: str,
    bootstrap_samples: int = 2000,
    ci: float = 95.0,
    rng_seed: int = 42,
) -> MetricSummary:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return MetricSummary(metric=metric, mean=float("nan"), std=float("nan"), ci95_low=float("nan"), ci95_high=float("nan"), n_runs=0)

    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    ci_low, ci_high = bootstrap_mean_ci(
        arr,
        bootstrap_samples=bootstrap_samples,
        ci=ci,
        rng_seed=rng_seed,
    )
    return MetricSummary(
        metric=metric,
        mean=mean,
        std=std,
        ci95_low=ci_low,
        ci95_high=ci_high,
        n_runs=int(arr.size),
    )


def aggregate_seed_metrics(
    runs_df: pd.DataFrame,
    *,
    group_cols: list[str],
    metric_cols: list[str],
    bootstrap_samples: int = 2000,
    ci: float = 95.0,
    rng_seed: int = 42,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    grouped = runs_df.groupby(group_cols, dropna=False, sort=True)
    for group_values, group_df in grouped:
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        group_dict = dict(zip(group_cols, group_values))

        for metric in metric_cols:
            summary = summarize_metric(
                group_df[metric].astype(float).tolist(),
                metric=metric,
                bootstrap_samples=bootstrap_samples,
                ci=ci,
                rng_seed=rng_seed,
            )
            rows.append(
                {
                    **group_dict,
                    "Metric": summary.metric,
                    "Mean": round(summary.mean, 4),
                    "Std": round(summary.std, 4),
                    "CI95_Low": round(summary.ci95_low, 4),
                    "CI95_High": round(summary.ci95_high, 4),
                    "NumSeeds": summary.n_runs,
                }
            )

    return pd.DataFrame(rows)
