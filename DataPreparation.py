from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

project_path = Path(__file__).resolve().parent
dataset_path = project_path / "Dataset" / "diabetic_data.csv"
output_path = project_path / "Outputs"

def prepare_data():
    raw = pd.read_csv(dataset_path, keep_default_na=False)

    excluded_codes = [11, 13, 14, 19, 20, 21]

    df = raw.loc[
        ~raw["discharge_disposition_id"].isin(excluded_codes)
    ].reset_index(drop=True)

    groups = df["patient_nbr"].copy()
    y = df["readmitted"].copy()

    X = df.drop(columns=[
        "encounter_id",
        "patient_nbr",
        "readmitted"
    ]).copy()

    categorical_codes = [
        "admission_type_id",
        "discharge_disposition_id",
        "admission_source_id"
    ]

    for column in categorical_codes:
        X[column] = X[column].astype(str)

    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.40,
        random_state=42
    )

    train_index, holdout_index = next(
        first_split.split(X, y, groups)
    )

    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    validation_position, test_position = next(
        second_split.split(
            X.iloc[holdout_index],
            y.iloc[holdout_index],
            groups.iloc[holdout_index]
        )
    )

    validation_index = holdout_index[validation_position]
    test_index = holdout_index[test_position]

    partitions = {
        "Training": train_index,
        "Validation": validation_index,
        "Testing": test_index
    }

    return raw, df, X, y, groups, partitions

def main():
    raw, df, X, y, groups, partitions = prepare_data()

    print("=" * 65)
    print("DATA CLEANING FOR MACHINE LEARNING")
    print("DATA PREPARATION AND LEAKAGE PREVENTION")
    print("=" * 65)

    print("\nDATASET ELIGIBILITY")
    print("Original encounters:", len(raw))
    print("Death or hospice encounters excluded:", len(raw) - len(df))
    print("Eligible encounters:", len(df))
    print("Eligible unique patients:", groups.nunique())

    print("\nFEATURE PREPARATION")
    print("Predictor attributes:", X.shape[1])
    print("Numerical predictors:", len(X.select_dtypes(include="number").columns))
    print("Categorical predictors:", len(X.select_dtypes(exclude="number").columns))
    print("Encounter identifier excluded:", "encounter_id" not in X.columns)
    print("Patient identifier excluded:", "patient_nbr" not in X.columns)
    print("Target excluded from predictors:", "readmitted" not in X.columns)
    print("Target classes retained:", y.nunique())

    print("\nENCODED MISSING OR INVALID CATEGORIES")

    missing_codes = {
        "admission_type_id": [5, 6, 8],
        "discharge_disposition_id": [18, 25, 26],
        "admission_source_id": [9, 15, 17, 20, 21]
    }

    for column, codes in missing_codes.items():
        print(column + ":", df[column].isin(codes).sum())

    print("\nPATIENT-AWARE DATASET PARTITIONING")

    partition_summary = []

    for name, indices in partitions.items():
        partition_summary.append({
            "Partition": name,
            "Encounters": len(indices),
            "Patients": groups.iloc[indices].nunique(),
            "Percentage": round(len(indices) / len(df) * 100, 2)
        })

    print(pd.DataFrame(partition_summary).to_string(index=False))

    print("\nTARGET DISTRIBUTION BY PARTITION")

    class_summary = pd.DataFrame({
        name: y.iloc[indices].value_counts()
        for name, indices in partitions.items()
    })

    print(class_summary.to_string())

    train_patients = set(groups.iloc[partitions["Training"]])
    validation_patients = set(groups.iloc[partitions["Validation"]])
    test_patients = set(groups.iloc[partitions["Testing"]])

    train_validation = len(train_patients & validation_patients)
    train_test = len(train_patients & test_patients)
    validation_test = len(validation_patients & test_patients)

    print("\nDATA LEAKAGE VERIFICATION")
    print("Training-validation patient overlap:", train_validation)
    print("Training-testing patient overlap:", train_test)
    print("Validation-testing patient overlap:", validation_test)

    combined_indices = [
        int(index)
        for indices in partitions.values()
        for index in indices
    ]

    assert train_validation == 0
    assert train_test == 0
    assert validation_test == 0
    assert len(combined_indices) == len(df)
    assert len(set(combined_indices)) == len(df)
    assert X.shape[1] == 47
    assert "encounter_id" not in X.columns
    assert "patient_nbr" not in X.columns
    assert "readmitted" not in X.columns
    assert y.nunique() == 3

    for indices in partitions.values():
        assert y.iloc[indices].nunique() == 3

    assignments = df[["encounter_id", "patient_nbr"]].copy()
    assignments["Partition"] = ""

    for name, indices in partitions.items():
        assignments.loc[indices, "Partition"] = name

    assert assignments["Partition"].ne("").all()

    output_path.mkdir(exist_ok=True)

    assignments.to_csv(
        output_path / "DatasetPartitions.csv",
        index=False
    )

    print("\nPREPARATION STATUS")
    print("All partition validation checks passed.")
    print("No patient overlap between partitions.")
    print("No data-driven cleaning applied.")
    print("Partition assignments saved: DatasetPartitions.csv")
    print("Original dataset remains unchanged.")
    print("=" * 65)

if __name__ == "__main__":
    main()