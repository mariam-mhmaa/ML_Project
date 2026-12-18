# CSE382 clustering completion checklist

| Authority | Check | Evidence location |
|---|---|---|
| Course §§6, 10, 16 | H2-only, outcome-independent attributes, task-specific cleaning and encodings, reproducible selection and leakage audit | Completion report and `outputs/clustering/completion/protocol.json` |
| Course §10 | Fit K-Means on the full dataset where practical | Final eligible H2 fitting counts and coverage audit |
| Course §§10–12 | Compare baseline and tuned K-Means and GMM, justify counts and search, report Silhouette, Davies–Bouldin and runtime | Same-row development ledger and complete-cohort descriptive comparison |
| Course §§9–10 | Distinguish model PCA from 2-D visualization, report retained variance and interpret segments | Completion report, projections and explorer |
| Course §§10, 18–20 | Third algorithm, optimized hierarchical run and practical dendrogram | Team handoff for Member 5 and shared comparison inputs |
| Course §§5, 13, 17–18 | Runnable analysis, reproducible local fit and artifact-backed inference, usable viewer, keep serialized pipelines out of the ZIP | Completion commands, frozen configuration, CLI, HTML and clean-checkout checks |
| Team workflow and evaluation practice | Protect the supervised split and fit preprocessing on approved development rows. Keep the revealed benchmark test separate from revised selection | Isolation audit, pinned benchmark and explicit validation/descriptive labels |
| Contribution choice | Provide comprehensive GMM assignments as well as full K-Means coverage and compare both baselines on that same cohort | Complete-cohort outputs and per-booking assignment ledger |

The supplied project description is the authority for course items. Sections 9 and 18 also require supervised PCA/LDA work and the combined application, which remain team responsibilities. The complete-cohort GMM fit is a contribution choice. The model-selection split, reference geometries, coverage definition and cluster naming are methodological choices documented in the completion report.
