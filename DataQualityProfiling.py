from pathlib import Path
import pandas as pd

project_path = Path(__file__).resolve().parent
dataset_path = project_path / "Dataset" / "diabetic_data.csv"

df = pd.read_csv(dataset_path, keep_default_na=False)

missing_mask = df.eq("?")
missing_counts = missing_mask.sum()
missing_counts = missing_counts[missing_counts > 0].sort_values(ascending=False)

missing_summary = pd.DataFrame({
    "Missing Count": missing_counts,
    "Missing Percentage": (missing_counts / len(df) * 100).round(2)
})

categorical_data = df.select_dtypes(exclude="number")
blank_values = categorical_data.apply(
    lambda column: column.str.strip().eq("").sum()
).sum()

unique_counts = df.nunique()
constant_columns = unique_counts[unique_counts == 1]
patient_counts = df["patient_nbr"].value_counts()

print("=" * 65)
print("DATA CLEANING FOR MACHINE LEARNING")
print("DATA QUALITY PROFILING")
print("=" * 65)

print("\nMISSING VALUE ANALYSIS")
print(missing_summary.to_string())
print("\nAttributes containing missing markers:", len(missing_counts))
print("Total question-mark missing values:", missing_mask.sum().sum())
print("Records containing missing markers:", missing_mask.any(axis=1).sum())
print("Records without missing markers:", (~missing_mask.any(axis=1)).sum())
print("Native null values:", df.isna().sum().sum())
print("Blank values:", blank_values)

print("\nCATEGORICAL VALUE ANALYSIS")
print(df["gender"].value_counts().to_string())

print("\nCONSTANT ATTRIBUTES")
print(constant_columns.to_string())

print("\nHIGH CARDINALITY ATTRIBUTES")
print(categorical_data.nunique().sort_values(ascending=False).head(5).to_string())

print("\nPATIENT ENCOUNTER ANALYSIS")
print("Total encounters:", len(df))
print("Unique patients:", df["patient_nbr"].nunique())
print("Patients with multiple encounters:", patient_counts.gt(1).sum())
print("Encounters beyond first encounter:", len(df) - df["patient_nbr"].nunique())
print("Exact duplicate records:", df.duplicated().sum())

print("\nLABORATORY TEST CATEGORY VALIDATION")
print("None values in max_glu_serum:", df["max_glu_serum"].eq("None").sum())
print("None values in A1Cresult:", df["A1Cresult"].eq("None").sum())

print("\nTARGET CLASS DISTRIBUTION")
target_summary = pd.DataFrame({
    "Count": df["readmitted"].value_counts(),
    "Percentage": (df["readmitted"].value_counts(normalize=True) * 100).round(2)
})
print(target_summary.to_string())

print("\nPROFILING STATUS")
print("Data quality profiling completed.")
print("No cleaning operations applied.")
print("Original dataset remains unchanged.")
print("=" * 65)