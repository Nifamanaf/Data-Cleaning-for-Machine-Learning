import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from BaselineModel import output_path, METRICS, load_experiment_data, make_baseline_pipeline, fit_and_evaluate
from CleaningStrategies import make_cleaning_pipeline
from AdaptiveCleaning import load_selection


def main():
    selection = load_selection()
    X, y, groups, partitions = load_experiment_data()
    train, test = partitions["Training"], partitions["Testing"]
    X_train, y_train = X.iloc[train], y.iloc[train]
    X_test, y_test = X.iloc[test], y.iloc[test]
    assert set(groups.iloc[train]).isdisjoint(groups.iloc[test])
    labels = ["NO", ">30", "<30"]
    models = [("Baseline", make_baseline_pipeline()),
              ("Selected cleaning", make_cleaning_pipeline(selection["Configuration"]))]
    records, matrices = [], []
    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("FINAL HELD-OUT TEST EVALUATION")
    print("=" * 65)
    print("\nFROZEN EXPERIMENT CONFIGURATION")
    print("Selected validation strategy:", selection["Strategy"])
    print("Cleaning configuration:", selection["Configuration"])
    print("Training encounters:", len(train))
    print("Testing encounters:", len(test))
    print("Model and cleaning configuration fixed before test evaluation: True")
    for name, pipeline in models:
        metrics, predictions = fit_and_evaluate(pipeline, X_train, y_train, X_test, y_test)
        matrix = confusion_matrix(y_test, predictions, labels=labels)
        assert matrix.sum() == len(test)
        records.append({"Strategy": name, "Training Encounters": len(train),
                        "Testing Encounters": len(test), **metrics})
        for i, actual in enumerate(labels):
            for j, predicted in enumerate(labels):
                matrices.append({"Strategy": name, "Actual": actual, "Predicted": predicted,
                                 "Count": int(matrix[i, j])})
        print("\n" + name.upper())
        for metric in METRICS:
            print(f"{metric}: {metrics[metric]:.4f}")
        print("Encoded features:", metrics["Encoded Features"])
        print("Confusion matrix (NO, >30, <30):")
        print(matrix)
        print(classification_report(y_test, predictions, labels=labels, digits=4, zero_division=0))
    results = pd.DataFrame(records)
    results.to_csv(output_path / "FinalTestResults.csv", index=False)
    pd.DataFrame(matrices).to_csv(output_path / "FinalConfusionMatrices.csv", index=False)
    print("FINAL TEST COMPARISON")
    for metric in METRICS:
        print(f"{metric} difference: {results.loc[1, metric] - results.loc[0, metric]:+.4f}")
    print("No strategy changes based on test performance.")
    print("Results saved: FinalTestResults.csv")
    print("Confusion matrices saved: FinalConfusionMatrices.csv")
    positions = np.arange(len(METRICS))
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, row in results.iterrows():
        bars = ax.bar(positions + (i - 0.5) * 0.34, [row[m] for m in METRICS],
                      width=0.34, label=row["Strategy"])
        ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(positions, METRICS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Held-out test performance")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output_path / "FinalPerformance.png", dpi=180)
    print("Figure saved: FinalPerformance.png")
    plt.show()
    scalability = pd.read_csv(output_path / "ScalabilityResults.csv")
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, subset in scalability.groupby("Strategy", sort=False):
        subset = subset.sort_values("Training Encounters")
        ax.plot(subset["Training Encounters"], subset["Training Time (Seconds)"], marker="o", label=name)
    ax.set_xlabel("Training encounters")
    ax.set_ylabel("Median training time (seconds)")
    ax.set_title("Training scalability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path / "Scalability.png", dpi=180)
    print("Figure saved: Scalability.png")
    plt.show()
    print("\nFINAL EVALUATION STATUS")
    print("Baseline and selected cleaning evaluated on identical test encounters.")
    print("Original dataset remains unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()