"""Run from repo root: python -m src.classification.train_logistic_regression."""
from src.classification.experiment_utils import (options,load_development,outdir,
    artifact_dir,run_search,evaluate_cv)
from src.classification.model_pipelines import logistic_pipeline,logistic_grid


def main():
    args=options(__doc__).parse_args()
    X,y,cv,folds=load_development()
    dest=outdir(args.quick,'logistic_regression')
    artifacts=artifact_dir(args.quick)
    est=logistic_pipeline()
    evaluate_cv(est,X,y,cv,folds,dest/'baseline',artifacts/'lr_baseline.joblib',
                'Logistic Regression baseline','logistic_regression','original','baseline')
    best,meta=run_search(est,logistic_grid(quick=args.quick),X,y,cv,dest/'tuned','grid')
    evaluate_cv(best,X,y,cv,folds,dest/'tuned',artifacts/'lr_tuned.joblib',
                'Logistic Regression tuned','logistic_regression','original','tuned',meta)

if __name__=='__main__':
    main()
