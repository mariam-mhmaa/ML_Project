"""Explicit final holdout evaluation for Member 3 after team freeze; NOT for tuning."""
import argparse
import json
import joblib
import pandas as pd
from src.classification.experiment_utils import ROOT,DATA,artifact_dir,score,plot_oof,json_write,text_hash
from src.classification.model_pipelines import BookingCleanup
from src.preprocessing.classification.preprocessing import PREDICTOR_COLUMNS,TARGET_COLUMN

EXPERIMENTS={
    'rf_baseline':'random_forest/baseline','rf_tuned':'random_forest/tuned',
    'lr_baseline':'logistic_regression/baseline','lr_tuned':'logistic_regression/tuned',
    'lr_pca':'dimensionality_reduction/pca','lr_lda':'dimensionality_reduction/lda',
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-final-test',action='store_true',required=True)
    p.add_argument('--selected',choices=EXPERIMENTS,required=True,help='Member 2 candidate selected by CV before opening holdout.')
    args=p.parse_args()
    base=ROOT/'outputs/classification/milestone2'
    dest=base/'final_test'
    if dest.exists():
        raise SystemExit('Final test directory already exists. Do not repeat test-driven selection.')
    # Require every full experiment and its original data hash before opening holdout.
    for key,path in EXPERIMENTS.items():
        meta=json.loads((base/path/'metadata.json').read_text(encoding='utf-8'))
        if meta['data_hash']!=text_hash(DATA) or not (artifact_dir(False)/f'{key}.joblib').is_file():
            raise SystemExit('Missing or inconsistent full-run artifacts/metadata.')
    dest.mkdir(parents=True)
    json_write(dest/'freeze_manifest.json',{'selected_member2_candidate':args.selected,'evaluated':list(EXPERIMENTS),
        'selection_basis':'development CV before holdout','threshold':0.5,'note':'Member 3 coordinates team-wide selection; not necessarily deployed model.'})
    raw=pd.read_csv(ROOT/'data/preprocessed/test.csv',dtype=str,keep_default_na=False)
    X=raw[PREDICTOR_COLUMNS]
    y=pd.to_numeric(raw[TARGET_COLUMN],errors='raise').to_numpy(dtype=int)
    train=BookingCleanup().fit_transform(pd.read_csv(DATA)[PREDICTOR_COLUMNS])
    test=BookingCleanup().fit_transform(X)
    # Outer split groups complete rows; identical selected inputs may still cross it.
    seen=train.drop_duplicates().assign(_seen=1)
    overlap=test.merge(seen,how='left',on=PREDICTOR_COLUMNS)['_seen'].notna()
    json_write(dest/'overlap_audit.json',{'test_rows':len(test),'test_rows_matching_development_predictors':int(overlap.sum()),
        'fraction':float(overlap.mean()),'note':'Predictor overlap is a limitation of fixed shared outer split; no rows removed.'})
    rows=[]
    for key in EXPERIMENTS:
        model=joblib.load(artifact_dir(False)/f'{key}.joblib')
        m,pred,prob=score(model,X,y)
        folder=dest/key
        folder.mkdir()
        plot_oof(y,pred,prob,folder,key+' final test')
        pd.DataFrame({'actual':y,'predicted':pred,'probability_canceled':prob}).to_csv(folder/'predictions.csv',index=False)
        rows.append({'experiment':key,'preselected_member2_candidate':key==args.selected,**m})
    table=pd.DataFrame(rows)
    table.to_csv(dest/'test_metrics.csv',index=False)
    print(table.to_string(index=False))

if __name__=='__main__':
    main()
