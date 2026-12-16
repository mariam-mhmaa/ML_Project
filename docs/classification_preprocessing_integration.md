# Member 2 — integration of the shared preprocessing revision

## What changed

Original main commit `9176e5723c96d398449dbf5072da71b122b53f41` is integrated with the previously completed classifier branch (`4222216dae1e159d7a8591b02d1e02aea8f43be8`). The original main branch is not modified.

| Step | Historical experiment | Integrated pipeline |
|---|---|---|
| Source | Prepared task CSV | Shared train.csv, with verified legacy reconstruction |
| Children missing | Fixed zero | Fold-local training median |
| Predictor cleaning | Member 2 wrapper using original rules | Shared predictor-only cleaner plus approved country aliases |
| RF numeric processing | Passthrough | Median imputation; no scaling |
| LR/PCA/LDA numeric processing | StandardScaler | Median imputation then StandardScaler |
| Categorical processing | One-hot, unknown categories ignored | Unchanged |
| Features, labels, folds, hyperparameters | Original settings | Unchanged |

The shared training split has 63,329 rows, including 26,462 canceled bookings and four missing Children values. Neither the split nor the fold file changed. Filling missing Children with zero for the compatibility check reconstructs the old prepared CSV byte-for-byte after normalizing line endings; its SHA-256 matches the original experiment metadata. Grouping checks retain historical folds and also confirm that matching new inputs cannot cross folds.

## Evidence and decision

[Exact input equivalence audit](../outputs/classification/milestone2_shared/integration/input_equivalence.json) compares the actual updated preprocessing prefixes to original encoder / scaler settings on the historical development data. It checks feature names and exact matrix values for RF, sparse LR, and the dense representation shared by PCA and LDA. Each is tested on five training/validation pairs and the full development data (18 old-versus-new comparisons total). The audit confirms the median is zero, with 605 encoded features on full development fit. No classifiers were trained in this check; the reserved test file was not read. The selected PCA/LDA settings, row order and labels have not changed.

**Decision:** reuse the six historical model search results rather than repeating 1,040 search CV fits. Their means, pooled confusion matrices, and findings remain unchanged. Population standard deviation (ddof=0) is now recalculated from saved five-fold scores for the comparison tables/figures; the original per-run files preserve the historical sample SD values and timing measurements.

The initial integration audit was executed in Python 3.12 / sklearn 1.8. The final audit and refit were successfully repeated in the pinned Python 3.14.4 / sklearn 1.9.1 environment. All 26 unit tests passed. The [refit manifest](../outputs/classification/milestone2_shared/integration/refit_manifest.json) records six successful full-development fits and reload checks. Across 30 validation fits, every one of the 379,974 predicted classes matched the recorded out-of-fold predictions; the maximum probability difference was 4.44e-16. Mean F1 and population SD match all six recorded fold sets. No search was repeated and no reserved test data was evaluated. Source, data, fold and freeze hashes were checked against the final branch.

## Refit and replay (no hyperparameter search)

```powershell
python -m unittest discover -s tests -p "test_classification_milestone2.py" -v
python -m src.classification.refit_frozen --jobs 4
```

The refit script:
1. Checks exact package pins and historical candidate/settings provenance.
2. Runs the above preprocessing audit.
3. Replays only each of the six selected configurations on the same five folds and compares class predictions and mean F1 to the saved OOF evidence. Reports any numerical probability difference; fails closed if a class prediction or F1 changes or the maximum absolute probability difference exceeds 1e-7.
4. Fits on all development data and verifies reload predictions including missing-Children examples. Saves six new local artifacts under `artifacts/classification/milestone2_shared/`; previous artifacts and search logs are untouched.
5. Writes `outputs/classification/milestone2_shared/integration/refit_manifest.json` only if every check passes. It records actual file hashes, versions and source provenance. The holdout evaluator requires this manifest and checks each model's hash before opening test data.

This is 30 fixed CV fits plus six full fits, not a search. Runtime depends on the machine. If any check fails, stop and inspect the output; do not retune or open the test set in response. The team still needs to approve selection and coordinate independent holdout evaluation.

## Reporting

[Member 2 findings](classification_milestone2_results.md) and [comparison files](../outputs/classification/milestone2/comparison/) contain the measured search/evaluation results, verified final F1 and population SD, and measured final full-development fit times. The generated [refit table](../outputs/classification/milestone2/comparison/verified_refit_metrics.csv) records the five measured fold F1 values per model and prediction/reload checks. The proposed Member 2 candidate remains tuned Random Forest (development F1 = 0.818559). It is not yet a team-wide or test-set winner.
