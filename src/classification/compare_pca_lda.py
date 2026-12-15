"""Run from repo root: python -m src.classification.compare_pca_lda."""
from tempfile import TemporaryDirectory
from pathlib import Path
from joblib import Memory
from src.classification.experiment_utils import (options,load_development,outdir,
    artifact_dir,run_search,evaluate_cv)
from src.classification.model_pipelines import logistic_pipeline,logistic_grid


def main():
    p=options(__doc__)
    p.add_argument('--representation',choices=['pca','lda','both'],default='both')
    p.add_argument('--cache-dir',type=Path,default=None,help='Existing parent for temporary search cache.')
    args=p.parse_args()
    X,y,cv,folds=load_development()
    dest=outdir(args.quick,'dimensionality_reduction')
    artifacts=artifact_dir(args.quick)
    for rep in ['pca','lda'] if args.representation=='both' else [args.representation]:
        # Cache fold-local transformations only. Remove cache after search.
        with TemporaryDirectory(prefix=f'ml_{rep}_',dir=args.cache_dir) as temp:
            est=logistic_pipeline(rep,memory=Memory(temp,verbose=0))
            best,meta=run_search(est,logistic_grid(rep,args.quick),X,y,cv,dest/rep,'grid')
            best.set_params(memory=None)
        evaluate_cv(best,X,y,cv,folds,dest/rep,artifacts/f'lr_{rep}.joblib',
                    f'Logistic Regression + {rep.upper()}','logistic_regression',rep,'tuned',meta)

if __name__=='__main__':
    main()
