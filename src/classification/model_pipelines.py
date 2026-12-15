"""Model-specific, inference-ready classification pipelines for Milestone 2."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.preprocessing.classification.preprocessing import (
    PREDICTOR_COLUMNS, OHE_CATEGORICAL_COLUMNS, NUMERIC_COLUMNS,
    strip_text_whitespace, apply_missing_rules, collect_unexpected_missing_markers,
    build_preprocessor,
)

SEED = 42


class BookingCleanup(TransformerMixin, BaseEstimator):
    """Apply existing deterministic rules to ordinary booking predictors."""
    def fit(self, X, y=None):
        self.transform(X)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError('Booking input must be a pandas DataFrame with named columns.')
        missing = sorted(set(PREDICTOR_COLUMNS) - set(X.columns))
        if missing:
            raise ValueError(f'Missing booking fields: {missing}')
        frame = X.loc[:, PREDICTOR_COLUMNS].copy().astype('string').fillna('NULL')
        frame, _ = strip_text_whitespace(frame)
        frame['Country'] = frame['Country'].replace({'TMP': 'TLS', 'CN': 'CHN'})
        frame, _ = apply_missing_rules(frame)
        issues = collect_unexpected_missing_markers(frame)
        if not issues.empty:
            raise ValueError(f'Unexpected missing booking fields: {issues.to_dict("records")}')
        for col in NUMERIC_COLUMNS:
            values = pd.to_numeric(frame[col], errors='raise')
            if values.isna().any() or not np.isfinite(values.to_numpy(dtype=float)).all() or (values % 1 != 0).any():
                raise ValueError(f'{col} must contain finite whole numbers.')
            frame[col] = values.astype('int64')
        if not frame['IsRepeatedGuest'].isin([0, 1]).all():
            raise ValueError('IsRepeatedGuest must be 0 or 1.')
        for col in OHE_CATEGORICAL_COLUMNS:
            frame[col] = frame[col].astype(str)
        return frame


def random_forest_pipeline(jobs=-1):
    """Original Milestone 1 encoder and default RF plus deterministic cleanup."""
    return Pipeline([
        ('cleanup', BookingCleanup()),
        ('preprocessor', build_preprocessor()),
        ('model', RandomForestClassifier(random_state=SEED, n_jobs=jobs)),
    ])


def logistic_pipeline(representation='original', memory=None):
    """Scale numerical features, retain one-hot indicators on their 0/1 scale."""
    if representation not in ('original', 'pca', 'lda'):
        raise ValueError(f'Unknown representation: {representation}')
    dense = representation != 'original'
    prep = ColumnTransformer([
        ('categorical', OneHotEncoder(handle_unknown='ignore', sparse_output=not dense),
         OHE_CATEGORICAL_COLUMNS),
        ('numeric', StandardScaler(), NUMERIC_COLUMNS),
    ], sparse_threshold=0.0 if dense else 1.0, verbose_feature_names_out=False)
    reduction = {
        'original': 'passthrough',
        'pca': PCA(n_components=25, svd_solver='randomized', random_state=SEED),
        'lda': LinearDiscriminantAnalysis(n_components=1, solver='svd'),
    }[representation]
    # Current sklearn API: l1_ratio=0 is L2, 1 is L1 (>=1.8).
    return Pipeline([
        ('cleanup', BookingCleanup()), ('preprocessor', prep),
        ('reduction', reduction),
        ('model', LogisticRegression(solver='liblinear', l1_ratio=0.0,
                                     max_iter=2000, random_state=SEED)),
    ], memory=memory)


RF_SPACE = {
    'model__n_estimators': [100, 150, 200, 300],
    'model__max_depth': [8, 12, 16, 24, 32, None],
    'model__min_samples_leaf': [1, 2, 5, 10, 20],
    'model__min_samples_split': [2, 5, 10, 20],
    'model__max_features': ['sqrt', 'log2', 0.1, 0.2],
    'model__criterion': ['gini', 'entropy'],
    'model__max_samples': [None, 0.65, 0.85],
    'model__class_weight': [None, 'balanced'],
    'model__ccp_alpha': [0.0, 0.00001, 0.0001],
}


def logistic_grid(representation='original', quick=False):
    grid = {
        'model__C': [0.1, 1.0] if quick else [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
        'model__l1_ratio': [0.0] if quick else [0.0, 1.0],
        'model__class_weight': [None] if quick else [None, 'balanced'],
    }
    if representation == 'pca':
        grid['reduction__n_components'] = [10, 25] if quick else [10, 25, 50, 100, 200]
    return grid
