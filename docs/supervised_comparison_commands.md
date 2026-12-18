# Unified supervised comparisons: usage

Run from **ML_Project**, using the environment with the existing requirements installed:

```powershell
python -m src.classification.compare_all_classification
python -m src.regression.compare_all_regression
```

These commands read saved development experiment results only. They do not train, tune, load fitted artifacts, open the reserved test set, or alter existing experiment/comparison files. Rerunning replaces only their own unified outputs. No Markdown report is generated.

## Separate output folders

```text
outputs/supervised_comparison/
  classification/
    01_validation_f1.svg
    02_validation_metrics.svg
    03_generalization.svg
    04_confusion_matrices.svg
    05_roc_curves.svg
    06_precision_recall_curves.svg
    07_search_scores.svg
    all_metrics.csv
    ranking.csv
    fold_metrics.csv
    search_scores.csv
    methodology.json
  regression/
    01_validation_rmse.svg
    02_validation_metrics.svg
    03_baseline_vs_tuned.svg
    04_generalization.svg
    05_runtime.svg
    06_pca_tradeoff.svg
    all_metrics.csv
    ranking.csv
    fold_metrics.csv
    tuning_changes.csv
    pca_tradeoff.csv
    methodology.json
```

## Reading the files

- Classification includes eight configurations; regression includes seven. Tables retain source paths. Original saved experiment data stays in its current locations.
- Main comparisons use five-fold means and population SD (`ddof=0`). Classification ranks by highest cancellation-class F1; regression ranks by lowest RMSE. Rankings do not perform a deployment freeze or final test evaluation.
- Classification OOF confusion matrices must each contain 63,329 records. The scripts check that labels, row identities and folds align across classifiers. Curve legends use pooled OOF AUC/AP, distinct from mean-fold metrics. AP is not trapezoidal PR-AUC.
- Search plots use saved candidate-row order, which can already be rank-sorted. Candidate indices are local to each search. No search is repeated.
- Regression selects the best saved negative-RMSE search row, reverses error-score signs, and derives each metric/SD from its own five scores. It checks agreement with saved summaries. Mean MSE is not obtained by squaring mean RMSE.
- Regression generalization includes only configurations with recorded training RMSE (currently the two Decision Trees). Missing training scores are not filled with invented values; their CSV cells remain empty.
- Runtime plots preserve recorded timings. A baseline CV total is not a hyperparameter search; totals can include refitting. Different execution environments and worker counts make these descriptive timings, not a controlled speed benchmark.
- The PCA panel obtains the component count from the selected search row. Original encoded dimensionality is reconstructed from saved categorical/numeric inventories, including Unknown categories and recorded missingness indicators. It does not fit an encoder or PCA.
- Colors identify model families; labels and hatches distinguish baseline, tuned and reduced representations. Classification ROC/PR line styles distinguish configurations within families.

The scripts have not been executed during implementation, as requested. After running them, open the SVGs to check layout in your viewer and inspect the generated CSV rankings. Missing or inconsistent required inputs raise an error instead of silently omitting configurations.
