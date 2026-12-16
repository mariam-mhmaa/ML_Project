"""Shared training-only evaluation and reporting. No test-set loading here."""
import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from src.preprocessing.classification.preprocessing import PREDICTOR_COLUMNS, TARGET_COLUMN, load_training_frame, prepare_training_frame
from src.classification.model_pipelines import SEED, BookingCleanup

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'data/preprocessed/train.csv'
OLD = ROOT / 'outputs/classification'
EXPECTED_RAW_HASH = '9dd854e3697de114dec9de5efa98087c57665330cf4f6b6d3c54d82ef88ef0ba'
EXPECTED_FOLD_HASH = '7a1ee50db03be318ace0149d5f12421797845cc5c94b9f3d1cc47ed94c5e8eac'
EXPECTED_HASH = '38928ce36b1a77d4906664294f5bb8ecdc7947bb554703951ec256ce9146e7d2'


def text_hash(path):
    return hashlib.sha256(path.read_text(encoding='utf-8').encode('utf-8')).hexdigest()


def legacy_equivalent_frame(data):
    """Recover the prior prepared data for compatibility checking only."""
    old = data.copy()
    old["Children"] = old["Children"].fillna(0).astype("int64")
    return old


def frame_hash(data):
    return hashlib.sha256(data.to_csv(index=False, lineterminator="\n").encode("utf-8")).hexdigest()


def load_development():
    """Use the shared split; prove the historical data and folds are unchanged."""
    if text_hash(DATA) != EXPECTED_RAW_HASH:
        raise ValueError("Shared training split changed. Coordinate a new evaluation protocol.")
    data = prepare_training_frame(load_training_frame(DATA))
    if list(data.columns) != PREDICTOR_COLUMNS + [TARGET_COLUMN] or len(data) != 63329:
        raise ValueError("Unexpected classification training schema or length.")
    X = BookingCleanup().fit_transform(data[PREDICTOR_COLUMNS])
    y = data[TARGET_COLUMN].astype(int).to_numpy()
    legacy = legacy_equivalent_frame(X.assign(**{TARGET_COLUMN: y}))
    if frame_hash(legacy) != EXPECTED_HASH:
        raise ValueError("Historical prepared input cannot be reconstructed exactly.")
    if set(y) != {0, 1}:
        raise ValueError("Expected binary labels.")
    fold_path = OLD / "cv_fold_assignments.csv"
    if text_hash(fold_path) != EXPECTED_FOLD_HASH:
        raise ValueError("Historical fold file changed.")
    a = pd.read_csv(fold_path).sort_values("row_index")
    groups = legacy.groupby(PREDICTOR_COLUMNS, sort=False, dropna=False).ngroup().to_numpy()
    if not np.array_equal(a["row_index"], np.arange(len(X))) or not np.array_equal(a["group_id"], groups):
        raise ValueError("Historical fold file does not match historical rows/groups.")
    folds = a["fold"].to_numpy()
    if set(folds) != set(range(5)) or a.groupby("group_id")["fold"].nunique().max() != 1:
        raise ValueError("Invalid historical fold assignments.")
    # Check that new groups (including actual missing values) remain together.
    current_groups = X.groupby(PREDICTOR_COLUMNS, sort=False, dropna=False).ngroup()
    if pd.DataFrame({"group": current_groups, "fold": folds}).groupby("group")["fold"].nunique().max() != 1:
        raise ValueError("New selected-input groups cross historical folds.")
    cv = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(5)]
    for tr, va in cv:
        if len(set(y[tr])) != 2 or len(set(y[va])) != 2:
            raise ValueError("Both classes required in each fold.")
    return X, y, cv, folds


def options(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument('--quick', action='store_true', help='Reduced search; all five folds; separate outputs/artifacts.')
    p.add_argument('--jobs', type=int, default=-1, help='RF estimator worker count; search itself is serial.')
    return p


def outdir(quick, experiment):
    return ROOT / 'outputs/classification' / ('milestone2_shared_quick' if quick else 'milestone2_shared') / experiment


def artifact_dir(quick):
    return ROOT / 'artifacts/classification' / ('milestone2_shared_quick' if quick else 'milestone2_shared')


def json_write(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str, allow_nan=False), encoding='utf-8')


def metrics(y, pred, prob):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred), precision=precision_score(y,pred,zero_division=0),
        recall=recall_score(y,pred,zero_division=0), f1=f1_score(y,pred,zero_division=0),
        roc_auc=roc_auc_score(y,prob), average_precision=average_precision_score(y,prob),
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def positive_prob(est, X):
    return est.predict_proba(X)[:, list(est.classes_).index(1)]


def score(est, X, y):
    prob = positive_prob(est, X)
    pred = est.predict(X).astype(int)
    return metrics(y,pred,prob), pred, prob


def plot_oof(y,pred,prob,folder,label):
    for name, fn in [('confusion_matrix', lambda ax: ConfusionMatrixDisplay.from_predictions(y,pred,labels=[0,1],ax=ax,colorbar=False)),
                     ('roc_curve', lambda ax: RocCurveDisplay.from_predictions(y,prob,ax=ax)),
                     ('precision_recall_curve', lambda ax: PrecisionRecallDisplay.from_predictions(y,prob,ax=ax))]:
        fig, ax = plt.subplots(figsize=(6,5))
        fn(ax)
        ax.set_title(label)
        fig.tight_layout()
        fig.savefig(folder/f'{name}.png',dpi=150)
        plt.close(fig)


def run_search(est, space, X, y, cv, folder, method, trials=40):
    folder.mkdir(parents=True,exist_ok=True)
    common = dict(scoring='f1', cv=cv, n_jobs=1, refit=False, return_train_score=True,
                  error_score='raise', verbose=2)
    if method == 'randomized':
        search = RandomizedSearchCV(est,space,n_iter=trials,random_state=SEED,**common)
    elif method == 'grid':
        search = GridSearchCV(est,space,**common)
    else:
        raise ValueError(method)
    print(f'\n{method} search: {folder.name}',flush=True)
    start = time.perf_counter()
    search.fit(X,y)
    elapsed = time.perf_counter()-start
    table = pd.DataFrame(search.cv_results_).sort_values('rank_test_score')
    table['train_validation_f1_gap'] = table['mean_train_score']-table['mean_test_score']
    table.to_csv(folder/'search_results.csv',index=False)
    meta = dict(method=method, scoring='f1 (positive class 1)', search_space=space,
                candidates=len(table), folds=len(cv), best_params=search.best_params_,
                best_cv_f1=float(search.best_score_), search_seconds=elapsed, seed=SEED)
    json_write(folder/'search_summary.json',meta)
    print(f'Best CV F1: {search.best_score_:.6f}; {search.best_params_}',flush=True)
    return clone(est).set_params(**search.best_params_), meta


def evaluate_cv(est, X, y, cv, folds, folder, artifact_path, label, model_name, representation, status, search_meta=None):
    folder.mkdir(parents=True,exist_ok=True)
    artifact_path.parent.mkdir(parents=True,exist_ok=True)
    # Disable disk caching for timed evaluation and saved pipeline portability.
    est = clone(est).set_params(memory=None)
    rows=[]
    preds=np.full(len(y),-1,dtype=int)
    probs=np.full(len(y),np.nan)
    for k,(tr,va) in enumerate(cv):
        m=clone(est)
        start=time.perf_counter()
        m.fit(X.iloc[tr],y[tr])
        fit=time.perf_counter()-start
        train,_,_=score(m,X.iloc[tr],y[tr])
        val,pred,prob=score(m,X.iloc[va],y[va])
        preds[va]=pred
        probs[va]=prob
        rows.append(dict(fold=k,fit_seconds=fit,**{f'train_{a}':b for a,b in train.items()},**{f'val_{a}':b for a,b in val.items()}))
        print(f'{label} fold {k+1}/{len(cv)}: train F1={train["f1"]:.4f}; validation F1={val["f1"]:.4f}; fit={fit:.2f}s',flush=True)
    if (preds<0).any() or not np.isfinite(probs).all():
        raise RuntimeError('Incomplete OOF predictions')
    per=pd.DataFrame(rows)
    per.to_csv(folder/'fold_metrics.csv',index=False)
    pd.DataFrame(dict(row_index=np.arange(len(y)),fold=folds,actual=y,predicted=preds,probability_canceled=probs)).to_csv(folder/'oof_predictions.csv',index=False)
    summary=dict(experiment=label,model=model_name,representation=representation,status=status,
                 folds=len(cv),threshold=0.5,fit_seconds_mean=float(per.fit_seconds.mean()),
                 fit_seconds_total=float(per.fit_seconds.sum()),search_seconds=float((search_meta or {}).get('search_seconds',0)))
    for metric in ['accuracy','precision','recall','f1','roc_auc','average_precision']:
        for part in ['train','val']:
            summary[f'{part}_{metric}_mean']=float(per[f'{part}_{metric}'].mean())
            summary[f'{part}_{metric}_std']=float(per[f'{part}_{metric}'].std(ddof=0))
    summary['f1_gap']=summary['train_f1_mean']-summary['val_f1_mean']
    summary.update({f'oof_{k}':v for k,v in metrics(y,preds,probs).items()})
    # Refit fixed configuration on ALL development data, never test data.
    start=time.perf_counter()
    fitted=clone(est).fit(X,y)
    summary['full_fit_seconds']=time.perf_counter()-start
    reduction=fitted.named_steps.get('reduction','passthrough')
    summary['encoded_features']=len(fitted.named_steps['preprocessor'].get_feature_names_out())
    summary['model_input_features']=int(fitted.named_steps['model'].n_features_in_)
    if representation=='pca':
        ratio=reduction.explained_variance_ratio_
        cum=np.cumsum(ratio)
        summary['pca_explained_variance']=float(cum[-1])
        pd.DataFrame(dict(component=np.arange(1,len(ratio)+1),explained_variance_ratio=ratio,cumulative_explained_variance=cum)).to_csv(folder/'pca_explained_variance.csv',index=False)
        fig,ax=plt.subplots(figsize=(7,4))
        ax.plot(np.arange(1,len(cum)+1),cum)
        ax.set(xlabel='Retained principal components',ylabel='Cumulative explained variance',ylim=(0,1.01))
        ax.grid(alpha=.25)
        fig.tight_layout()
        fig.savefig(folder/'pca_explained_variance.png',dpi=150)
        plt.close(fig)
    joblib.dump(fitted,artifact_path,compress=3)
    reloaded=joblib.load(artifact_path)
    np.testing.assert_allclose(positive_prob(fitted,X.iloc[:25]),positive_prob(reloaded,X.iloc[:25]),rtol=0,atol=1e-12)
    np.testing.assert_array_equal(fitted.predict(X.iloc[:25]),reloaded.predict(X.iloc[:25]))
    plot_oof(y,preds,probs,folder,label)
    pd.DataFrame([summary]).to_csv(folder/'summary.csv',index=False)
    try:
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError,subprocess.CalledProcessError):
        commit=None
    json_write(folder/'metadata.json',dict(summary=summary,search=search_meta,model_params=fitted.named_steps['model'].get_params(),
        representation=representation,artifact=str(artifact_path.relative_to(ROOT)),source_commit=commit,
        data_hash=text_hash(DATA) if DATA.exists() else None,legacy_data_hash=EXPECTED_HASH,fold_hash=text_hash(OLD/'cv_fold_assignments.csv') if (OLD/'cv_fold_assignments.csv').exists() else None,
        source_hashes={str(p.relative_to(ROOT)):text_hash(p) for p in sorted((ROOT/'src/classification').glob('*.py'))},
        input_fields=PREDICTOR_COLUMNS,seed=SEED,python=platform.python_version(),sklearn=sklearn.__version__,pandas=pd.__version__,numpy=np.__version__,
        note='Development CV only. Tuned CV results use the same folds as selection and may be optimistic. Final test not read.'))
    print(f'{label}: CV F1={summary["val_f1_mean"]:.6f}, gap={summary["f1_gap"]:.6f}; outputs: {folder}',flush=True)
    return summary
