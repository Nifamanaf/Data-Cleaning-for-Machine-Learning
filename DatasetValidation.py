from pathlib import Path
import pandas as pd

project_path = Path(__file__).resolve().parent
dataset_path = project_path / "Dataset" / "diabetic_data.csv"

df = pd.read_csv(dataset_path, keep_default_na=False)

print("=" * 65)
print("DATA CLEANING FOR MACHINE LEARNING")
print("DATASET VALIDATION")
print("=" * 65)

print("\nDataset filename:", dataset_path.name)
print("Dataset size (MB):", round(dataset_path.stat().st_size / 1000000, 2))
print("Total records:", df.shape[0])
print("Total attributes:", df.shape[1])
print("Total data cells:", df.size)

print("\nDATA STRUCTURE")
print("Numerical attributes:", len(df.select_dtypes(include="number").columns))
print("Non-numerical attributes:", len(df.select_dtypes(exclude="number").columns))
print("Exact duplicate records:", df.duplicated().sum())
print("Unique encounter IDs:", df["encounter_id"].nunique())
print("Unique patient IDs:", df["patient_nbr"].nunique())
print("Duplicate encounter IDs:", df["encounter_id"].duplicated().sum())

print("\nTARGET VARIABLE")
print("Target attribute: readmitted")
print("Target classes:", df["readmitted"].nunique())
print(df["readmitted"].value_counts().to_string())

assert df.shape == (101766, 50), "Unexpected dataset dimensions."
assert df["encounter_id"].is_unique, "Duplicate encounter IDs detected."
assert set(df["readmitted"].unique()) == {"NO", ">30", "<30"}, "Unexpected target classes."

print("\nVALIDATION STATUS")
print("All structural validation checks passed.")
print("Original dataset remains unchanged.")
print("=" * 65)# -*- coding: utf-8 -*-

