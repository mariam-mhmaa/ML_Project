"""Combine completed Member 2 validation runs; does not fit any models."""
from src.classification.experiment_utils import options,outdir,ROOT
import matplotlib.pyplot as plt
import pandas as pd

EXPERIMENTS=['random_forest/baseline','random_forest/tuned','logistic_regression/baseline',
             'logistic_regression/tuned','dimensionality_reduction/pca','dimensionality_reduction/lda']


def main():
    parser=options(__doc__)
    parser.add_argument("--shared-runs", action="store_true", help="Use newly rerun shared-preprocessing experiments instead of retained historical runs.")
    args=parser.parse_args()
    base=outdir(args.quick,'comparison').parent if args.quick or args.shared_runs else ROOT / "outputs/classification/milestone2"
    dest=base/'comparison'
    dest.mkdir(parents=True,exist_ok=True)
    paths=[base/p/'summary.csv' for p in EXPERIMENTS]
    missing=[str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if missing:
        raise SystemExit('Run missing experiments first:\n'+'\n'.join(missing))
    data=pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
    for i, directory in enumerate(EXPERIMENTS):
        fold_data = pd.read_csv(base / directory / "fold_metrics.csv")
        if len(fold_data) != 5:
            raise ValueError("Five recorded folds required")
        for metric in ["accuracy","precision","recall","f1","roc_auc","average_precision"]:
            for part in ["train","val"]:
                key = f"{part}_{metric}"
                data.loc[data.index[i], f"{key}_std"] = fold_data[key].std(ddof=0)
    data.to_csv(dest/'all_metrics.csv',index=False)
    cols=['experiment','val_accuracy_mean','val_precision_mean','val_recall_mean','val_f1_mean',
          'val_f1_std','val_roc_auc_mean','val_average_precision_mean','train_f1_mean','f1_gap',
          'model_input_features','fit_seconds_mean','search_seconds']
    data[cols].to_csv(dest/'comparison.csv',index=False)
    data[data.model=='logistic_regression'].to_csv(dest/'representation_comparison.csv',index=False)
    print(data[cols].round(4).to_string(index=False))
    for name,metrics in [('f1_train_validation',['train_f1_mean','val_f1_mean']),
                         ('validation_metrics',['val_accuracy_mean','val_precision_mean','val_recall_mean','val_f1_mean']),
                         ('fit_time',['fit_seconds_mean'])]:
        ax=data.set_index('experiment')[metrics].plot.bar(figsize=(11,6),rot=25)
        ax.set_ylabel('Seconds' if name=='fit_time' else 'Score')
        ax.grid(axis='y',alpha=.2)
        if name!='fit_time':
            ax.set_ylim(0,1.05)
        ax.figure.tight_layout()
        ax.figure.savefig(dest/f'{name}.png',dpi=150)
        plt.close(ax.figure)
    historical=pd.read_csv(ROOT/'outputs/classification/cv_validation_summary_mean_std.csv')
    old=float(historical.loc[historical.model=='random_forest','f1_canceled_mean'].iloc[0])
    new=float(data.iloc[0].val_f1_mean)
    print(f'M1 historical RF CV F1={old:.6f}; M2 rerun={new:.6f}; difference={new-old:+.6f}')
    print(f'Comparison saved in {dest}. Use validation results for model selection; no test set read.')

if __name__=='__main__':
    main()
