"""Compare duration features using the repository's synthetic data generator."""

import json

import numpy as np
import pandas as pd

from llm_pipeline.cleaning import clean_data
from llm_pipeline.config import MODEL_FEATURES, RANDOM_SEED, SHEET_TO_GROUP
from llm_pipeline.modeling import (
    _fit_ridge,
    _predict_ridge,
    _standardize_train_test,
    kfold_indices,
    make_model_frame,
    regression_metrics,
)
from scripts.create_sample_data import RANDOM_SEED as SAMPLE_SEED, _make_group


def synthetic_model_frame():
    rng = np.random.default_rng(SAMPLE_SEED)
    frames = [
        _make_group(count, group, 1, rng).assign(source_sheet=sheet, treatment_group=group)
        for (sheet, group), count in zip(SHEET_TO_GROUP.items(), (73, 29), strict=True)
    ]
    return make_model_frame(clean_data(pd.concat(frames, ignore_index=True)))


def evaluate_duration(frame):
    # Hold the published model's ridge penalty fixed to isolate the feature changes.
    alpha = 30.0
    duration = "intervention_months"
    interaction = "duration_x_pre_cobb"
    base = [feature for feature in MODEL_FEATURES if feature not in (duration, interaction)]
    variants = {
        "without_duration": base,
        "with_duration": [*base, duration],
        "with_duration_and_interaction": MODEL_FEATURES,
    }
    y = frame["cobb_change"].to_numpy(dtype=float)
    indices = np.arange(len(frame))
    splits = [kfold_indices(len(frame), seed=RANDOM_SEED + repeat) for repeat in range(50)]
    rng = np.random.default_rng(RANDOM_SEED)
    # Reuse the same resamples for every variant and keep group sizes fixed.
    groups = [
        np.flatnonzero(frame["treatment_group"].eq(group).to_numpy())
        for group in SHEET_TO_GROUP.values()
    ]
    samples = [
        np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        for _ in range(2000)
    ]
    results = {}
    repeat_errors = {}
    for name, features in variants.items():
        x = frame[features].to_numpy(dtype=float)
        metrics = []
        for folds in splits:
            predictions = np.empty(len(y))
            for test in folds:
                train = np.setdiff1d(indices, test)
                x_train, x_test, _, _ = _standardize_train_test(x[train], x[test])
                predictions[test] = _predict_ridge(x_test, _fit_ridge(x_train, y[train], alpha))
            metrics.append(regression_metrics(y, predictions))
        repeat_errors[name] = np.array([row["rmse"] for row in metrics])
        result = {metric: float(np.mean([row[metric] for row in metrics])) for metric in metrics[0]}
        if duration in features:
            contrasts = []
            reference = x.mean(axis=0, keepdims=True)
            # Compare a 6-to-12 month change at the sample mean baseline Cobb angle.
            change = np.zeros(len(features))
            change[features.index(duration)] = 6
            if interaction in features:
                change[features.index(interaction)] = 6 * reference[0, features.index("pre_cobb")]
            for sample in samples:
                x_train, _, _, std = _standardize_train_test(x[sample], reference)
                beta = _fit_ridge(x_train, y[sample], alpha)
                contrasts.append(float((change / std) @ beta[1:]))
            result["six_to_twelve_month_bootstrap_percentiles"] = np.percentile(
                contrasts, [2.5, 50, 97.5]
            ).tolist()
            gain = repeat_errors["without_duration"] - repeat_errors[name]
            result["rmse_gain"] = float(gain.mean())
            result["repeats_beating_without_duration"] = int((gain > 0).sum())
        results[name] = result
    ranges = {
        group: {
            column: [float(subset[column].min()), float(subset[column].max())]
            for column in ("age", "bone_age_stage", "pre_cobb", duration, "training_exposure_hours")
        }
        for group, subset in frame.groupby("treatment_group")
    }
    return {"rows": len(frame), "alpha": alpha, "models": results, "observed_ranges": ranges}


if __name__ == "__main__":
    print(json.dumps(evaluate_duration(synthetic_model_frame()), indent=2))
