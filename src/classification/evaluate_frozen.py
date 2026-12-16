"""Explicit final holdout evaluation for Member 3 after team freeze; NOT for tuning."""
import argparse
import joblib
import pandas as pd
from src.classification.experiment_utils import ROOT,artifact_dir,score,plot_oof,json_write,load_development
from src.classification.model_pipelines import BookingCleanup
from src.preprocessing.classification.preprocessing import PREDICTOR_COLUMNS,TARGET_COLUMN

from src.classification.refit_frozen import EXPERIMENTS, verify_refit_manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--confirm-final-test',action='store_true',required=True)
    p.add_argument('--selected',choices=EXPERIMENTS,required=True,help='Member 2 candidate selected by CV before opening holdout.')
    args=p.parse_args()
    base=ROOT/'outputs/classification/milestone2_shared'
    dest=base/'final_test'
    if dest.exists() or (ROOT / "outputs/classification/milestone2/final_test").exists():
        raise SystemExit('Final test directory already exists. Do not repeat test-driven selection.')
    # Require the compatible, verified six-artifact refit manifest before opening holdout.
    verify_refit_manifest()
    train, _, _, _ = load_development()
    dest.mkdir(parents=True)
    json_write(dest/'freeze_manifest.json',{'selected_member2_candidate':args.selected,'evaluated':list(EXPERIMENTS),
        'selection_basis':'development CV before holdout','threshold':0.5,'note':'Member 3 coordinates team-wide selection; not necessarily deployed model.'})
    raw=pd.read_csv(ROOT/'data/preprocessed/test.csv',dtype=str,keep_default_na=False)
    X=raw[PREDICTOR_COLUMNS]
    y=pd.to_numeric(raw[TARGET_COLUMN],errors='raise').to_numpy(dtype=int)
    test=BookingCleanup().fit_transform(X)
    train=train.assign(Children=train.Children.fillna(0))
    test=test.assign(Children=test.Children.fillna(0))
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
