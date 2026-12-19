# Clustering research scripts

These scripts produced supporting evidence that is already saved under `outputs/clustering/`.
They are **not** needed to fit, restore or use the final K-Means and GMM models, and the GUI does not run them.

| Script | Evidence it produced |
|---|---|
| `focused_investigation.py`, `investigation_*.py`, `templates/` | Extra hyperparameter search, A/B/C comparison, weight sensitivity and cancellation description → `outputs/clustering/final_investigation/` |
| `robustness_review.py`, `robustness_review_summary.py` | Retrospective temporal (arrival-date) checks → `outputs/clustering/robustness_review/` |
| `report_experiments.py`, `report_figures.py` | Report figures and the equal-budget experiment → `outputs/clustering/report/` |
| `build_report.py` | Original Word draft builder (the edited Word file is now the source) |

The core pipeline lives one folder up:

| File | Role |
|---|---|
| `src/preprocessing/clustering/population.py` | Duplicate groups and the fit / validation / test split |
| `src/preprocessing/clustering/feature_contract.py`, `transformers.py` | Allowed features, feature engineering, preprocessing fitted on fitting rows only |
| `src/clustering/completion_study.py` | Model-selection search and stability checks |
| `src/clustering/completion.py` | Freeze, full-cohort fit, saved pipelines, `restore` check and inference |
| `src/clustering/common.py`, `evaluation.py`, `profiles.py` | Shared fitting, metrics and cluster profiles |

Run any research script from the repository root, e.g. `python -m src.clustering.research.robustness_review_summary`.
