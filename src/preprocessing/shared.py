"""Shared count parsing and training-only median imputation.

Missing source values stay missing until a pipeline is fitted. Every task gets
its own imputer instance; no statistics are learned from the full dataset here.
"""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


COUNT_MISSING_MARKERS = {"", "NA", "N/A", "NAN", "NULL", "NONE", "?"}


def parse_child_counts(values: pd.Series) -> pd.Series:
    """Preserve unknown counts as NaN; reject invalid observed child counts."""
    text = values.astype("string").str.strip()
    missing = text.isna() | text.str.upper().isin(COUNT_MISSING_MARKERS)
    parsed = pd.to_numeric(text.mask(missing), errors="coerce").astype(float)
    invalid = (~missing & parsed.isna()) | (parsed.notna() & ~np.isfinite(parsed))
    observed = parsed.dropna()
    if invalid.any() or observed.lt(0).any() or observed.mod(1).ne(0).any():
        raise ValueError("Children must contain nonnegative whole numbers or missing values")
    return parsed


class TrainingMedianImputer(SimpleImputer):
    """One median policy shared by all three task pipelines.

    The standard sklearn implementation supplies fold-local statistics and the
    existing optional regression missingness indicators. An entirely missing
    training column fails explicitly instead of dropping a feature or inventing
    a median. Validation transforms reuse the fitted statistics unchanged.
    """

    def __init__(self, *, add_indicator=False):
        super().__init__(strategy="median", add_indicator=add_indicator)

    def fit(self, X, y=None):
        missing_columns = np.asarray(pd.isna(X)).all(axis=0)
        if missing_columns.any():
            names = np.asarray(getattr(X, "columns", np.arange(len(missing_columns))))
            raise ValueError(f"Cannot learn a median from entirely missing columns: {names[missing_columns].tolist()}")
        return super().fit(X, y)
