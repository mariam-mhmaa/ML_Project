"""Fitted mixed feature preprocessing with reproducible column lineage."""

from copy import deepcopy
from math import isfinite, sqrt

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.preprocessing.clustering.feature_contract import FEATURES, GROUPS, engineer, normalize_sources, validate_features
from src.preprocessing.shared import TrainingMedianImputer


MISSING, UNSEEN, RARE = "<Missing>", "<Unseen>", "<Rare>"
RESERVED = {MISSING, UNSEEN, RARE}
SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def _positive(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _config(config):
    if set(config) - {"name", "features", "group_weights", "allow_overlap", "drop_constants", "pca"}:
        raise ValueError("Unexpected preprocessing configuration option")
    specs = config["features"]
    validate_features([spec["name"] for spec in specs], config.get("allow_overlap", False))
    weights = config.get("group_weights", {})
    if set(weights) - set(GROUPS):
        raise ValueError("Unknown behavioural group weight")
    for weight in weights.values():
        _positive(weight, "Group squared-distance weight")
    for spec in specs:
        feature = FEATURES[spec["name"]]
        options = {"name", "weight"}
        if feature.kind == "nominal":
            options |= {"rare_threshold", "missing", "unseen", "normalize_onehot"}
            threshold = spec.get("rare_threshold", 0)
            if not 0 <= threshold < 1:
                raise ValueError("Rare threshold must be a fraction in [0,1)")
            if spec.get("missing", "observed") not in {"observed", "indicator", "error"}:
                raise ValueError("Unknown missing category policy")
            if spec.get("unseen", "ignore") not in {"ignore", "indicator", "rare", "error"}:
                raise ValueError("Unknown unseen category policy")
        elif feature.kind == "cyclical":
            options |= {"normalize_cycle"}
        else:
            options |= {"transform", "scaler", "upper_quantile"}
            if spec.get("transform", "identity") not in {"identity", "log1p", "sqrt"}:
                raise ValueError("Unsupported numerical transformation")
            scale = spec.get("scaler", "none")
            if scale not in {*SCALERS, "none", "bounded"}:
                raise ValueError("Unsupported scaler")
            if feature.kind in {"binary", "ratio"} and spec.get("transform", "identity") != "identity":
                raise ValueError("Use identity for binary and ratio features")
            if "upper_quantile" in spec and (scale != "bounded" or not 0 < spec["upper_quantile"] <= 1):
                raise ValueError("Upper quantile requires bounded scaling and a value in (0,1]")
        if set(spec) - options:
            raise ValueError(f"Unexpected options for {spec['name']}: {sorted(set(spec) - options)}")
        _positive(spec.get("weight", 1), "Feature squared-distance weight")
    pca = config.get("pca")
    if pca is not None:
        if set(pca) - {"n_components", "whiten"} or "n_components" not in pca:
            raise ValueError("PCA requires n_components and optional whiten")
        components = pca["n_components"]
        if (isinstance(components, bool) or
            not ((isinstance(components, int) and components >= 1) or
                 (isinstance(components, float) and 0 < components < 1))):
            raise ValueError("PCA components must be a positive integer or explained-variance fraction")
    return specs


class BookingPreprocessor(TransformerMixin, BaseEstimator):
    """Expose column provenance and preserve fitting state at inference."""

    def __init__(self, config):
        self.config = config

    def _source(self, frame):
        src = normalize_sources(frame, self.sources_)
        if self.child_imputer_ is not None:
            src["Children"] = self.child_imputer_.transform(src[["Children"]])[:, 0]
        return src

    @staticmethod
    def _as_category(values):
        if values.isin(RESERVED).any():
            raise ValueError("Source categories collide with reserved tokens")
        return values.fillna(MISSING)

    def _fit_field(self, spec, values):
        feature = FEATURES[spec["name"]]
        factor = sqrt(spec.get("weight", 1) * self.config_.get("group_weights", {}).get(feature.group, 1))
        state = {"factor": factor, "spec": spec, "feature": feature}
        if feature.kind == "nominal":
            counts = self._as_category(values).value_counts()
            if spec.get("missing") == "error" and MISSING in counts:
                raise ValueError(f"Missing category in {spec['name']}")
            rare = set(counts[counts.lt(spec.get("rare_threshold", 0) * len(values))].index) - {MISSING}
            known = set(counts.index)
            levels = known - rare
            if rare or spec.get("unseen") == "rare":
                levels.add(RARE)
            if spec.get("missing") == "indicator":
                levels.add(MISSING)
            if spec.get("unseen") == "indicator":
                levels.add(UNSEEN)
            state.update(known=known, rare=rare, levels=sorted(levels), fitted_counts=counts.to_dict())
            if spec.get("normalize_onehot", False):
                state["factor"] /= sqrt(2)
        elif feature.kind == "cyclical":
            if spec.get("normalize_cycle", False):
                state["factor"] /= 2
        else:
            arr = self._numeric(values, spec)
            scale = spec.get("scaler", "none")
            if scale == "bounded":
                state["ceiling"] = float(np.quantile(arr, spec.get("upper_quantile", .99)))
                if state["ceiling"] <= 0:
                    self.fit_warnings_.append(f"{spec['name']} has zero fitted upper bound")
            elif scale in SCALERS:
                if scale == "robust" and np.quantile(arr, .75) == np.quantile(arr, .25):
                    raise ValueError(f"{spec['name']} has zero fitted IQR. Choose another scaling method.")
                state["scaler"] = SCALERS[scale]().fit(arr)
        return state

    @staticmethod
    def _numeric(values, spec):
        arr = np.asarray(values, dtype=float).reshape(-1, 1)
        transform = spec.get("transform", "identity")
        if transform == "log1p":
            return np.log1p(arr)
        if transform == "sqrt":
            return np.sqrt(arr)
        return arr

    def _transform_field(self, state, values):
        feature, spec = state["feature"], state["spec"]
        if feature.kind == "nominal":
            values = self._as_category(values)
            if spec.get("missing") == "error" and values.eq(MISSING).any():
                raise ValueError(f"Missing category in {spec['name']}")
            novel = ~values.isin(state["known"]) & values.ne(MISSING)
            policy = spec.get("unseen", "ignore")
            if policy == "error" and novel.any():
                raise ValueError(f"Unseen category in {spec['name']}")
            values = values.mask(values.isin(state["rare"]), RARE)
            if policy in {"indicator", "rare"}:
                values = values.mask(novel, UNSEEN if policy == "indicator" else RARE)
            codes = pd.Index(state["levels"]).get_indexer(values)
            arr = np.zeros((len(values), len(state["levels"])))
            valid = codes >= 0
            arr[np.flatnonzero(valid), codes[valid]] = 1
        elif feature.kind == "cyclical":
            arr = values
        else:
            arr = self._numeric(values, spec)
            if "scaler" in state:
                arr = state["scaler"].transform(arr)
            if "ceiling" in state:
                ceiling = state["ceiling"]
                arr = np.clip(arr / ceiling, 0, 1) if ceiling else np.zeros_like(arr)
        return arr * state["factor"]

    def _field_manifest(self, state, start):
        feature, spec = state["feature"], state["spec"]
        name = spec["name"]
        if feature.kind == "nominal":
            columns = [f"{name}={level}" for level in state["levels"]]
        elif feature.kind == "cyclical":
            columns = [f"{name}.sin", f"{name}.cos"]
        else:
            columns = [name]
        return [{
            "position": start + offset, "name": column, "conceptual_feature": name,
            "sources": list(feature.sources), "group": feature.group, "engineering": feature.formula,
            "transformation": spec.get("transform", "identity"), "scaling": spec.get("scaler", "none"),
            "encoding": {"nominal": "one_hot", "cyclical": "cyclical"}.get(feature.kind, feature.kind),
            "multiplier": state["factor"], "fitted_upper_bound": state.get("ceiling"),
            "children_imputation": "fit_median_before_engineering" if "Children" in feature.sources else None,
            "category": state["levels"][offset] if feature.kind == "nominal" else None,
            "missing_policy": spec.get("missing", "observed") if feature.kind == "nominal" else None,
            "unseen_policy": spec.get("unseen", "ignore") if feature.kind == "nominal" else None,
            "rare_threshold": spec.get("rare_threshold", 0) if feature.kind == "nominal" else None,
        } for offset, column in enumerate(columns)]

    def fit(self, X, y=None):
        if len(X) == 0:
            raise ValueError("The fitting population is empty")
        self.config_ = deepcopy(self.config)
        self.fit_ids_hash_ = joblib.hash(X.index.tolist())
        specs = _config(self.config_)
        self.sources_ = tuple(dict.fromkeys(source for spec in specs for source in FEATURES[spec["name"]].sources))
        self.child_imputer_ = None
        if "Children" in self.sources_:
            children = normalize_sources(X, ("Children",))
            self.child_imputer_ = TrainingMedianImputer().fit(children)
        src = self._source(X)
        self.fit_warnings_, self.fields_, self.input_manifest_ = [], [], []
        blocks = []
        for spec in specs:
            values = engineer(spec["name"], src)
            state = self._fit_field(spec, values)
            self.fields_.append(state)
            self.input_manifest_.extend(self._field_manifest(state, len(self.input_manifest_)))
            blocks.append(self._transform_field(state, values))
        matrix = self._stack(blocks)
        constant = np.ptp(matrix, axis=0) == 0
        self.keep_ = ~constant if self.config_.get("drop_constants", False) else np.ones(len(constant), dtype=bool)
        for entry, is_constant, kept in zip(self.input_manifest_, constant, self.keep_, strict=True):
            entry.update(constant_on_fit=bool(is_constant), retained=bool(kept))
            if is_constant:
                self.fit_warnings_.append(f"Constant fitting column {entry['name']}")
        if not self.keep_.any():
            raise ValueError("All encoded columns were removed as constant")
        columns = [entry for entry in self.input_manifest_ if entry["retained"]]
        self.pca_ = None
        pca = self.config_.get("pca")
        if pca:
            selected = matrix[:, self.keep_]
            self.pca_ = PCA(svd_solver="full", **pca).fit(selected)
            limit = self.pca_.singular_values_[0] * max(selected.shape) * np.finfo(float).eps
            if (self.pca_.singular_values_ <= limit).any():
                raise ValueError("PCA retained a numerically null component. Reduce n_components.")
            self.output_manifest_ = [
                {"position": i, "name": f"PC{i + 1}", "encoding": "pca", "whiten": self.pca_.whiten,
                 "explained_variance_ratio": float(self.pca_.explained_variance_ratio_[i]),
                 "loadings": {entry["name"]: float(weight) for entry, weight in zip(columns, row, strict=True)}}
                for i, row in enumerate(self.pca_.components_)
            ]
        else:
            self.output_manifest_ = [dict(entry, position=i) for i, entry in enumerate(columns)]
        return self

    @staticmethod
    def _stack(blocks):
        matrix = np.hstack(blocks)
        if not np.isfinite(matrix).all() or matrix.shape[1] == 0:
            raise ValueError("Prepared matrix is nonfinite or empty")
        return matrix

    def transform(self, X):
        check_is_fitted(self, "output_manifest_")
        src = self._source(X)
        matrix = self._stack([
            self._transform_field(state, engineer(state["spec"]["name"], src))
            for state in self.fields_
        ])[:, self.keep_]
        if self.pca_ is not None:
            matrix = self.pca_.transform(matrix)
        if not np.isfinite(matrix).all():
            raise ValueError("Prepared matrix is nonfinite")
        return matrix

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_manifest_")
        return np.asarray([entry["name"] for entry in self.output_manifest_], dtype=object)

    def manifest(self):
        check_is_fitted(self, "output_manifest_")
        return {"config": deepcopy(self.config_), "encoded_columns": deepcopy(self.input_manifest_),
                "output_columns": deepcopy(self.output_manifest_), "warnings": self.fit_warnings_[:],
                "children_median": float(self.child_imputer_.statistics_[0]) if self.child_imputer_ is not None else None}

    def category_diagnostics(self, X):
        check_is_fitted(self, "output_manifest_")
        src = self._source(X)
        result = {}
        for state in self.fields_:
            if state["feature"].kind == "nominal":
                name = state["spec"]["name"]
                values = self._as_category(engineer(name, src))
                result[name] = {"fitting_counts": dict(state["fitted_counts"]),
                                "rare_levels": sorted(state["rare"]),
                                "missing_rows": int(values.eq(MISSING).sum()),
                                "unseen_rows": int((~values.isin(state["known"]) & values.ne(MISSING)).sum()),
                                "fitted_rare_rows": int(values.isin(state["rare"]).sum())}
        return result
