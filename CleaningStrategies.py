import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from BaselineModel import make_preprocessor, make_classifier

MISSING_CODES = {
    "admission_type_id": ("5", "6", "8"),
    "discharge_disposition_id": ("18", "25", "26"),
    "admission_source_id": ("9", "15", "17", "20", "21")
}
LAB_COLUMNS = ("max_glu_serum", "A1Cresult")
MISSING_LABEL = "__MISSING__"
RARE_LABEL = "__RARE__"


def standardise_missing(X):
    cleaned = X.copy()
    for column in cleaned.select_dtypes(exclude="number").columns:
        values = cleaned[column].astype(object)
        invalid = values.isna() | values.eq("?") | values.eq("")
        if column == "gender":
            invalid = invalid | values.eq("Unknown/Invalid")
        if column in MISSING_CODES:
            invalid = invalid | values.isin(MISSING_CODES[column])
        cleaned[column] = values.mask(invalid, np.nan)
    return cleaned


class AdaptiveCleaner(TransformerMixin, BaseEstimator):
    def __init__(self, missing_threshold=1.0, imputation="category", rare_min_count=0):
        self.missing_threshold = missing_threshold
        self.imputation = imputation
        self.rare_min_count = rare_min_count

    def fit(self, X, y=None):
        if not 0 < self.missing_threshold <= 1:
            raise ValueError("Missing threshold must be in (0, 1].")
        if self.imputation not in ("category", "mode"):
            raise ValueError("Imputation must be category or mode.")
        if not isinstance(self.rare_min_count, int) or self.rare_min_count < 0:
            raise ValueError("Rare minimum count must be a non-negative integer.")
        self.input_columns_ = X.columns.tolist()
        cleaned = standardise_missing(X)
        self.missing_rates_ = cleaned.isna().mean()
        self.drop_missing_ = self.missing_rates_[self.missing_rates_ > self.missing_threshold].index.tolist()
        remaining = cleaned.drop(columns=self.drop_missing_)
        counts = remaining.nunique(dropna=False)
        self.drop_constant_ = counts[counts <= 1].index.tolist()
        remaining = remaining.drop(columns=self.drop_constant_)
        self.kept_columns_ = remaining.columns.tolist()
        if not self.kept_columns_:
            raise ValueError("Cleaning removed all predictors.")
        self.categorical_columns_ = remaining.select_dtypes(exclude="number").columns.tolist()
        self.numeric_columns_ = remaining.select_dtypes(include="number").columns.tolist()
        self.fill_values_ = {}
        self.rare_keep_ = {}
        for column in self.categorical_columns_:
            values = remaining[column]
            modes = values.mode(dropna=True)
            fill = modes.iloc[0] if self.imputation == "mode" and len(modes) else MISSING_LABEL
            self.fill_values_[column] = fill
            if self.rare_min_count and column not in LAB_COLUMNS:
                frequencies = values.fillna(fill).value_counts()
                keep = set(frequencies[frequencies >= self.rare_min_count].index)
                keep.add(fill)
                self.rare_keep_[column] = keep
        for column in self.numeric_columns_:
            median = remaining[column].median()
            self.fill_values_[column] = float(median) if pd.notna(median) else 0.0
        return self

    def transform(self, X):
        if X.columns.tolist() != self.input_columns_:
            raise ValueError("Predictor columns differ from training schema.")
        cleaned = standardise_missing(X)[self.kept_columns_].copy()
        for column, fill in self.fill_values_.items():
            cleaned[column] = cleaned[column].fillna(fill)
        for column, keep in self.rare_keep_.items():
            cleaned[column] = cleaned[column].where(cleaned[column].isin(keep), RARE_LABEL)
        return cleaned


def make_cleaning_pipeline(config):
    return Pipeline([
        ("cleaning", AdaptiveCleaner(**config)),
        ("preprocessing", make_preprocessor()),
        ("classifier", make_classifier())
    ])


def strategy_config(row):
    return {
        "missing_threshold": float(row["Missing Threshold"]),
        "imputation": str(row["Imputation"]),
        "rare_min_count": int(row["Rare Minimum Count"])
    }


def matrix_storage(pipeline, X):
    matrix = pipeline[:-1].transform(X)
    if hasattr(matrix, "indptr"):
        actual_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    else:
        actual_bytes = matrix.nbytes
    dense_bytes = matrix.shape[0] * matrix.shape[1] * matrix.dtype.itemsize
    return int(actual_bytes), int(dense_bytes)
