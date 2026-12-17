from itertools import product
import json
import math
import pandas as pd
from BaselineModel import (output_path, METRICS, load_experiment_data, input_fingerprints,
                           fit_and_evaluate)
from CleaningStrategies import (make_cleaning_pipeline, strategy_config,
                                standardise_missing, matrix_storage, RARE_LABEL)

MISSING_THRESHOLDS = (1.0, 0.60, 0.40)
IMPUTATION_METHODS = ("category", "mode")
RARE_MIN_COUNT = 20
ENABLE_RARE_GROUPING = True
SELECTION_METRIC = "Macro F1"


def candidate_configs(thresholds, methods, rare_count, enable_rare):
    if not thresholds or not methods or not isinstance(rare_count, int) or rare_count < 1:
        raise ValueError("Provide valid thresholds, methods and positive rare count.")
    if any(not 0 < t <= 1 for t in thresholds) or any(m not in ("category", "mode") for m in methods):
        raise ValueError("Invalid cleaning configuration.")
    counts = (0, rare_count) if enable_rare else (0,)
    return [dict(missing_threshold=float(t), imputation=m, rare_min_count=r)
            for t, m, r in dict.fromkeys(product(thresholds, methods, counts))]


def rank_candidates(results, metric):
    if metric not in METRICS:
        raise ValueError("Selection metric must be one of the reported metrics.")
    return results.sort_values([metric, "Encoded Features", "Strategy"],
                               ascending=[False, True, True], kind="stable").reset_index(drop=True)


def load_selection():
    with (output_path / "SelectedStrategy.json").open(encoding="utf-8") as file:
        selection = json.load(file)
    assert selection["Fingerprints"] == input_fingerprints(), "Input files changed. Rerun development stages."
    comparison = pd.read_csv(output_path / "CleaningComparison.csv")
    best = rank_candidates(comparison, selection["Selection Metric"]).iloc[0]
    assert best["Strategy"] == selection["Strategy"]
    assert strategy_config(best) == selection["Configuration"]
    assert math.isclose(float(best[selection["Selection Metric"]]), selection["Validation Score"], abs_tol=1e-12)
    return selection


def main():
    X, y, groups, partitions = load_experiment_data()
    fingerprints = input_fingerprints()
    baseline = pd.read_csv(output_path / "BaselineResults.csv").iloc[0]
    for key, value in fingerprints.items():
        assert baseline[key] == value, "Baseline inputs changed. Rerun BaselineModel.py."
    train, validation = partitions["Training"], partitions["Validation"]
    X_train, y_train = X.iloc[train], y.iloc[train]
    X_validation, y_validation = X.iloc[validation], y.iloc[validation]
    assert baseline["Training Encounters"] == len(train) and baseline["Validation Encounters"] == len(validation)
    if SELECTION_METRIC not in METRICS:
        raise ValueError("Invalid selection metric.")
    configs = candidate_configs(MISSING_THRESHOLDS, IMPUTATION_METHODS, RARE_MIN_COUNT, ENABLE_RARE_GROUPING)
    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("ADAPTIVE CLEANING AND AUTOMATIC STRATEGY SELECTION")
    print("=" * 65)
    print("\nUSER CONFIGURATION")
    print("Missing thresholds:", MISSING_THRESHOLDS)
    print("Imputation methods:", IMPUTATION_METHODS)
    print("Rare grouping enabled:", ENABLE_RARE_GROUPING)
    print("Rare minimum count:", RARE_MIN_COUNT)
    print("Selection metric:", SELECTION_METRIC)
    print("Candidate configurations:", len(configs))
    print("Training encounters:", len(train))
    print("Validation encounters:", len(validation))
    print("\nCANDIDATE VALIDATION PERFORMANCE")
    records = []
    best_pipeline = None
    best_key = None
    for number, config in enumerate(configs, 1):
        name = f"C{number:02d}"
        pipeline = make_cleaning_pipeline(config)
        metrics, _ = fit_and_evaluate(pipeline, X_train, y_train, X_validation, y_validation)
        cleaner = pipeline.named_steps["cleaning"]
        actual_bytes, dense_bytes = matrix_storage(pipeline, X_train)
        row = {"Strategy": name, "Missing Threshold": config["missing_threshold"],
               "Imputation": config["imputation"], "Rare Minimum Count": config["rare_min_count"],
               "Retained Predictors": len(cleaner.kept_columns_), **metrics,
               "Training Matrix Bytes": actual_bytes, "Dense Equivalent Bytes": dense_bytes}
        records.append(row)
        key = (-row[SELECTION_METRIC], row["Encoded Features"], name)
        if best_key is None or key < best_key:
            best_key, best_pipeline = key, pipeline
        print(f"{name}: threshold={config['missing_threshold']:.2f}, "
              f"imputation={config['imputation']}, rare={config['rare_min_count']}, "
              f"F1={metrics['Macro F1']:.4f}, features={metrics['Encoded Features']}, "
              f"train seconds={metrics['Training Time (Seconds)']:.3f}", flush=True)
    comparison = rank_candidates(pd.DataFrame(records), SELECTION_METRIC)
    comparison.to_csv(output_path / "CleaningComparison.csv", index=False)
    best = comparison.iloc[0]
    cleaner = best_pipeline.named_steps["cleaning"]
    selection = {"Strategy": best["Strategy"], "Configuration": strategy_config(best),
                 "Selection Metric": SELECTION_METRIC, "Validation Score": float(best[SELECTION_METRIC]),
                 "Rare Benchmark Count": RARE_MIN_COUNT, "Fingerprints": fingerprints}
    with (output_path / "SelectedStrategy.json").open("w", encoding="utf-8") as file:
        json.dump(selection, file, indent=4, allow_nan=False)
    print("\nAUTOMATIC STRATEGY SELECTION")
    print("Selected strategy:", best["Strategy"])
    print("Missing threshold:", best["Missing Threshold"])
    print("Imputation:", best["Imputation"])
    print("Rare minimum count:", best["Rare Minimum Count"])
    print(f"Baseline {SELECTION_METRIC}: {baseline[SELECTION_METRIC]:.4f}")
    print(f"Selected {SELECTION_METRIC}: {best[SELECTION_METRIC]:.4f}")
    print(f"Difference: {best[SELECTION_METRIC] - baseline[SELECTION_METRIC]:+.4f}")
    print("Retained predictors:", len(cleaner.kept_columns_))
    print("Dropped for missingness:", ", ".join(cleaner.drop_missing_) or "None")
    print("Dropped constant predictors:", ", ".join(cleaner.drop_constant_) or "None")
    print("\nSELECTED CLEANING APPLICATION")
    summaries = []
    for name, frame in (("Training", X_train), ("Validation", X_validation)):
        before = standardise_missing(frame)
        after = cleaner.transform(frame)
        assert len(after) == len(frame) and not after.isna().any().any()
        for column in ("max_glu_serum", "A1Cresult"):
            assert after[column].eq("None").sum() == frame[column].eq("None").sum()
        row = {"Partition": name, "Encounters": len(frame), "Original Predictors": frame.shape[1],
               "Retained Predictors": after.shape[1], "Missing Before": int(before.isna().sum().sum()),
               "Missing After": int(after.isna().sum().sum()),
               "Rare Grouped Cells": int(after.eq(RARE_LABEL).sum().sum()),
               "Glucose None Preserved": int(after["max_glu_serum"].eq("None").sum()),
               "A1C None Preserved": int(after["A1Cresult"].eq("None").sum())}
        summaries.append(row)
        print(f"{name}: rows={row['Encounters']}, missing before={row['Missing Before']}, "
              f"missing after={row['Missing After']}, rare cells={row['Rare Grouped Cells']}")
    pd.DataFrame(summaries).to_csv(output_path / "SelectedCleaningSummary.csv", index=False)
    assert input_fingerprints() == fingerprints
    print("\nADAPTIVE CLEANING STATUS")
    print("Best cleaning configuration selected from validation metrics.")
    print("Selected cleaning fitted on training data only and applied.")
    print("All laboratory None categories preserved.")
    print("Testing partition reserved for final evaluation.")
    print("Results saved: CleaningComparison.csv")
    print("Selection saved: SelectedStrategy.json")
    print("Cleaning summary saved: SelectedCleaningSummary.csv")
    print("Original dataset remains unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()