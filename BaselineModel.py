from pathlib import Path
from time import perf_counter
import hashlib
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from DataPreparation import prepare_data

project_path = Path(__file__).resolve().parent
output_path = project_path / "Outputs"
METRICS = ("Accuracy", "Macro Precision", "Macro Recall", "Macro F1")


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def input_fingerprints():
    return {
        "Dataset SHA256": file_hash(project_path / "Dataset" / "diabetic_data.csv"),
        "Partitions SHA256": file_hash(output_path / "DatasetPartitions.csv")
    }


def load_experiment_data():
    raw, df, X, y, groups, partitions = prepare_data()
    saved = pd.read_csv(output_path / "DatasetPartitions.csv")
    assert len(saved) == len(df)
    assert saved["encounter_id"].equals(df["encounter_id"])
    assert saved["patient_nbr"].equals(df["patient_nbr"])
    for name, indices in partitions.items():
        assert saved["Partition"].iloc[indices].eq(name).all()
    assert saved.groupby("patient_nbr")["Partition"].nunique().max() == 1
    return X, y, groups, partitions


def make_classifier():
    return LogisticRegression(solver="newton-cg", max_iter=100,
                              class_weight="balanced", tol=0.0001)


def make_preprocessor():
    return ColumnTransformer([
        ("numerical", StandardScaler(), make_column_selector(dtype_include="number")),
        ("categorical", OneHotEncoder(handle_unknown="ignore"),
         make_column_selector(dtype_exclude="number"))
    ], sparse_threshold=1.0)


def make_baseline_pipeline(X_train=None):
    return Pipeline([("preprocessing", make_preprocessor()),
                     ("classifier", make_classifier())])


def evaluate_predictions(y_true, predictions):
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Macro Precision": precision_score(y_true, predictions, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, predictions, average="macro", zero_division=0),
        "Macro F1": f1_score(y_true, predictions, average="macro", zero_division=0)
    }


def fit_and_evaluate(pipeline, X_train, y_train, X_eval, y_eval):
    start = perf_counter()
    pipeline.fit(X_train, y_train)
    training_time = perf_counter() - start
    classifier = pipeline.named_steps["classifier"]
    iterations = int(classifier.n_iter_.max())
    assert iterations < classifier.max_iter, "Model convergence not confirmed."
    start = perf_counter()
    predictions = pipeline.predict(X_eval)
    prediction_time = perf_counter() - start
    features = len(pipeline.named_steps["preprocessing"].get_feature_names_out())
    return {
        "Encoded Features": features,
        **evaluate_predictions(y_eval, predictions),
        "Training Time (Seconds)": training_time,
        "Prediction Time (Seconds)": prediction_time,
        "Solver Iterations": iterations
    }, predictions


def main():
    X, y, groups, partitions = load_experiment_data()
    train, validation = partitions["Training"], partitions["Validation"]
    X_train, y_train = X.iloc[train], y.iloc[train]
    X_validation, y_validation = X.iloc[validation], y.iloc[validation]
    pipeline = make_baseline_pipeline(X_train)
    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("BASELINE MACHINE LEARNING MODEL")
    print("=" * 65)
    print("\nEXPERIMENT CONFIGURATION")
    print("Classifier: Logistic Regression")
    print("Solver: Newton-CG")
    print("Class weighting: Balanced")
    print("Primary metric: Macro F1-score")
    print("Training encounters:", len(X_train))
    print("Validation encounters:", len(X_validation))
    print("Original predictor attributes:", X_train.shape[1])
    print("Saved partition assignments verified: True")
    print("Adaptive cleaning applied: False")
    print("\nBASELINE TRAINING")
    results, predictions = fit_and_evaluate(pipeline, X_train, y_train, X_validation, y_validation)
    print("Training completed: True")
    print("Model converged: True")
    print("Solver iterations:", results["Solver Iterations"])
    print("Encoded predictor features:", results["Encoded Features"])
    print("Training time (seconds):", round(results["Training Time (Seconds)"], 4))
    print("\nVALIDATION PERFORMANCE")
    for name in METRICS:
        print(f"{name}: {results[name]:.4f}")
    print("Prediction time (seconds):", round(results["Prediction Time (Seconds)"], 4))
    print("\nCLASSIFICATION REPORT")
    print(classification_report(y_validation, predictions, digits=4, zero_division=0))
    pd.DataFrame([{"Strategy": "Baseline", "Training Encounters": len(train),
                   "Validation Encounters": len(validation), **results,
                   **input_fingerprints()}]).to_csv(output_path / "BaselineResults.csv", index=False)
    print("BASELINE STATUS")
    print("Baseline model successfully evaluated.")
    print("Preprocessing fitted on training data only.")
    print("Validation data used for performance measurement.")
    print("Testing partition reserved for final evaluation.")
    print("Results saved: BaselineResults.csv")
    print("Original dataset remains unchanged.")
    print("=" * 65)


if __name__ == "__main__":
    main()