# Member 2 — classification discussion guide

## What did I do?

I predicted whether a booking will be canceled (`IsCanceled = 1`). I improved the baseline Random Forest, trained and tuned Logistic Regression, and compared Logistic Regression on the original encoded representation, PCA and LDA.

## How did I prepare the data?

- Start with 63,329 development bookings and the same five stratified, grouped folds across all models. Keep the 15,833-row reserved test separate.
- Use 23 predictors (14 numeric, nine categorical); exclude outcome-related or timing-sensitive features.
- Missing numeric inputs use a training-only median. Four missing Children values receive zero because zero is the fitted median.
- One-hot encoding turns categorical values into binary indicators: 605 total encoded features on the full development set. The raw input is still 23 columns. Fold dimensions vary with the categories seen in training.
- RF does not need scaling. LR, PCA and LDA standardize the numeric features; binary indicators remain 0/1. Learn preprocessing and reductions in each training fold, not before splitting.

## What did the models achieve?

| Model | Validation F1 | Main takeaway |
|---|---:|---|
| RF baseline | 80.48% | Stronger than the LR baseline, but overfits |
| **RF tuned** | **81.86%** | Best Member 2 validation F1 |
| LR baseline | 76.08% | Linear baseline |
| LR tuned | 77.41% | Balancing classes improves recall and F1 |
| LR + PCA | 77.29% | 200 components retain 99.79% of the recorded input variance |
| LR + LDA | 76.99% | One discriminant component; highest recall (81.12%) |

## Questions I should be ready to answer

- **Why RandomizedSearchCV for RF, GridSearchCV for LR?** RF has a large nine-parameter search space. Sampling 40 configurations is more practical than exhaustively evaluating it. LR has fewer parameters, making a grid of 24 configurations manageable.
- **How did you reduce RF overfitting?** The selected model changes tree depth, leaf/split constraints, number of trees, feature/sample fractions and class weights. Train–validation F1 gap fell from 18.60 to 8.88 percentage points, while validation F1 rose by 1.38 points. The model is still not perfectly free of overfitting.
- **Why use F1 and not only accuracy?** F1 balances precision (how many predicted cancellations are real) and recall (how many actual cancellations are caught). It is the agreed positive-class selection metric.
- **PCA vs LDA?** PCA is unsupervised and keeps directions of high feature variance. LDA uses class labels to find a direction separating canceled and non-canceled bookings. Two classes permit at most one LDA component.
- **Did reducing features improve classification?** No: tuned ordinary LR was slightly better. PCA compressed 605 dimensions to 200 with a small F1 decrease; LDA compressed to one with a larger decrease but higher recall. Full-pipeline refit times were not faster for these reductions.
- **Which model would you select?** Tuned RF, by the fixed mean CV F1 criterion, pending the team's Decision Tree comparison and final reserved-test evaluation.
- **Are these test scores?** No. These are development cross-validation scores, and the same folds informed tuning and comparison. All six selected models have been refitted and verified; the independent holdout remains reserved.

See the [full measured results and diagrams](classification_milestone2_results.md) and [methodology](classification_milestone2.md).
