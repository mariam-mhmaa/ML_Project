"""Run from repo root: python -m src.classification.tune_random_forest."""
from src.classification.experiment_utils import (options, load_development, outdir,
    artifact_dir, run_search, evaluate_cv)
from src.classification.model_pipelines import random_forest_pipeline, RF_SPACE


def main():
    parser = options(__doc__)
    parser.add_argument('--trials', type=int, default=40)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error('--trials must be positive')
    X,y,cv,folds = load_development()
    dest=outdir(args.quick,'random_forest')
    artifacts=artifact_dir(args.quick)
    est=random_forest_pipeline(args.jobs)
    evaluate_cv(est,X,y,cv,folds,dest/'baseline',artifacts/'rf_baseline.joblib',
                'Random Forest baseline','random_forest','original','baseline')
    space=RF_SPACE if not args.quick else {
        'model__max_depth':[12,24], 'model__min_samples_leaf':[2,5],
        'model__n_estimators':[100], 'model__max_features':['sqrt']}
    best,meta=run_search(est,space,X,y,cv,dest/'tuned','randomized',
                        trials=min(args.trials,2) if args.quick else args.trials)
    evaluate_cv(best,X,y,cv,folds,dest/'tuned',artifacts/'rf_tuned.joblib',
                'Random Forest tuned','random_forest','original','tuned',meta)

if __name__=='__main__':
    main()
