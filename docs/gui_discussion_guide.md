# City Hotel demo guide

## Walkthrough

1. Open **Dataset** to explain what a row represents. Each row describes one reservation. ADR is the average daily room rate. IsCanceled records whether the reservation was canceled.
2. In **Models**, switch between regression and classification. Compare a baseline with the tuned version of the same model. A lower RMSE means smaller rate errors with extra weight on large misses. A higher F1 indicates a better balance between precision and recall for cancellations.
3. In **Tuning**, inspect the settings tried and compare their validation scores. A hyperparameter is a choice made before fitting, such as the number of trees. The GUI reads saved experiments so the TA can inspect them without rerunning a search.
4. In **Clustering**, explain why similar reservations are grouped without supplying target labels. Hierarchical clustering starts with separate observations and merges groups. Higher silhouette and lower Davies-Bouldin are preferable on the same evaluation sample. Both comparison views use the same scoring IDs across algorithms. Hierarchical clustering uses a 5,000-booking sample and extends the fitted tree with nearest-centroid assignments. See the [combined report](clustering/member5_comparison.md).
5. Open **Test a booking**. Check that both pipelines loaded. Click **Load example**, predict, then change lead time from 30 to 180 days and predict again. Use **Reset** to let the TA enter a new booking. Use the dataset years 2015-2017, at least one guest and at least one night.

## What happens when the TA submits a booking?

The browser sends one reservation to FastAPI on this computer. Python validates the fields, derives date components and creates a single row with the 23 predictors. The optional week field allows an exact match to a dataset record. Neither target is an input. Each saved pipeline applies its own fitted preprocessing and Random Forest. The app returns a nightly rate, a cancellation decision and an estimated cancellation probability. A probability is an estimate for this reservation, not the model's accuracy.

## What has been evaluated?

The demo uses the tuned Random Forests with the lowest regression RMSE and highest classification F1 in the saved five-fold validation rankings. Preparation refits them on development data. Loading the saved models avoids training during the demo. The displayed supervised validation scores do not measure performance on the reserved final test set. Entering a sample demonstrates inference and cannot establish accuracy without known outcomes.

## Where to look in the code

- `gui/booking.js` builds the form and submits a single booking.
- `main.py` loads the pipelines, validates input and returns predictions.
- `prepare_gui.py` fits and saves the two models.
- `gui/build.py` reads experiment outputs and creates the report data used by the browser.
- `tests/test_hotel_gui.py` checks input handling and compares predictions with direct model calls when both artifacts exist.
