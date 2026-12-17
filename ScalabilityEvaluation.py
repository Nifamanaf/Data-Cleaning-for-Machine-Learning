import numpy as np
import pandas as pd
from BaselineModel import output_path, load_experiment_data, fit_and_evaluate, make_baseline_pipeline
from CleaningStrategies import make_cleaning_pipeline, matrix_storage
from AdaptiveCleaning import load_selection

FRACTIONS = (0.25, 0.50, 1.00)
REPEATS = 2


def main():
    selection = load_selection()
    X, y, groups, partitions = load_experiment_data()
    train, validation = partitions["Training"], partitions["Validation"]
    patient_order = np.random.default_rng(42).permutation(groups.iloc[train].unique())
    selected = selection["Configuration"].copy()
    unpooled = {**selected, "rare_min_count": 0}
    pooled = {**selected, "rare_min_count": selection["Rare Benchmark Count"]}
    configurations = [("Baseline", None), ("Without rare grouping", unpooled),
                      ("With rare grouping", pooled)]
    X_validation, y_validation = X.iloc[validation], y.iloc[validation]
    rows = []
    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("EFFICIENCY AND SCALABILITY EVALUATION")
    print("=" * 65)
    print("\nEXPERIMENT CONFIGURATION")
    print("Training fractions:", FRACTIONS)
    print("Repeated timings per configuration:", REPEATS)
    print("Fixed validation encounters:", len(validation))
    print("Rare minimum count:", pooled["rare_min_count"])
    print("Sparse feature encoding enabled: True")
    print("\nSCALABILITY RESULTS")
    for fraction in FRACTIONS:
        patients = patient_order[:max(1, round(len(patient_order) * fraction))]
        subset = train[groups.iloc[train].isin(patients).to_numpy()]
        X_train, y_train = X.iloc[subset], y.iloc[subset]
        assert y_train.nunique() == 3
        for name, config in configurations:
            measurements = []
            for _ in range(REPEATS):
                pipeline = make_baseline_pipeline() if config is None else make_cleaning_pipeline(config)
                metrics, _ = fit_and_evaluate(pipeline, X_train, y_train, X_validation, y_validation)
                measurements.append(metrics)
            actual_bytes, dense_bytes = matrix_storage(pipeline, X_train)
            row = {"Training Fraction": fraction, "Strategy": name,
                   "Training Encounters": len(subset), "Training Patients": len(patients),
                   "Validation Encounters": len(validation), "Repeats": REPEATS,
                   **{key: float(np.median([m[key] for m in measurements])) for key in measurements[0]},
                   "Training Matrix Bytes": actual_bytes, "Dense Equivalent Bytes": dense_bytes,
                   "Sparse Storage Reduction Percent": 100 * (1 - actual_bytes / dense_bytes)}
            row["Training Encounters Per Second"] = len(subset) / row["Training Time (Seconds)"]
            rows.append(row)
            print(f"{fraction:.0%} | {name} | rows={len(subset)} | F1={row['Macro F1']:.4f} | "
                  f"features={int(row['Encoded Features'])} | train s={row['Training Time (Seconds)']:.3f} | "
                  f"matrix MiB={actual_bytes / 2**20:.2f}", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(output_path / "ScalabilityResults.csv", index=False)
    full = results.loc[results["Training Fraction"].eq(1.0)].set_index("Strategy")
    before, after = full.loc["Without rare grouping"], full.loc["With rare grouping"]
    print("\nFULL-SCALE OPTIMISATION COMPARISON")
    print("Encoded features without grouping:", int(before["Encoded Features"]))
    print("Encoded features with grouping:", int(after["Encoded Features"]))
    print(f"Macro F1 difference: {after['Macro F1'] - before['Macro F1']:+.4f}")
    print(f"Median training time without grouping: {before['Training Time (Seconds)']:.4f}")
    print(f"Median training time with grouping: {after['Training Time (Seconds)']:.4f}")
    print(f"Encoded matrix storage reduction from sparse representation: {after['Sparse Storage Reduction Percent']:.2f}%")
    print("Storage comparison uses encoded matrix bytes, not total process memory.")
    print("\nSCALABILITY STATUS")
    print("Nested patient-aware training subsets evaluated.")
    print("All cleaning and encoding fitted on training subsets only.")
    print("Testing partition remains reserved.")
    print("Results saved: ScalabilityResults.csv")
    print("=" * 65)


if __name__ == "__main__":
    main()