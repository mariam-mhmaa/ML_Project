"""Training-only feature contract for the Milestone 1 clustering baseline.

The clustering analysis describes booking behaviour known at booking creation.
Final outcomes and fields that can change later in the booking lifecycle are never
passed to the clustering algorithm.
"""

# --- Libraries we use ---
#Used to access files and directories so the same code can run on other laptops
from pathlib import Path

import numpy as np #Numerical and mathematical
import pandas as pd #Tabular data

#Machine learning and preprocessing tools
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.utils.validation import check_is_fitted

# --- Shared tools for missing child counts ---
#Member 1 in milstone 1 edited the preprocessing.py file to reuse 2 componenets from the preprocessing file
#Component 1: parse_child_counts: is a type function that validates and converts the child count from text to numerical
#Component 2: is a type class that Learns the median and repleces missing values
#So for now they are imported for later use
from src.preprocessing.shared import TrainingMedianImputer, parse_child_counts

# --- Training file and random seed ---
#Root directory of the Project
# _file_ represents the current python file,
# .resolve gets its absolut location and
# .parents[]moves upwards through the folders
PROJECT_ROOT = Path(__file__).resolve().parents[3]
#We training dataset only (which contains 63329 training records) to preserve test dataset and prevent it from influencing our feature engineering or experimental decisions
TRAIN_INPUT = PROJECT_ROOT / "data/preprocessed/train.csv"
#Used fixed random state for reproducability
RANDOM_STATE = 42

# --- Why we chose these 11 columns ---
# These source fields are available at booking creation and describe timing,
# party/stay size, repeat history, and explicitly requested services.
#Since we're trying to find meaningful groups based on similarities in their booking behaviour we need to decide clustering objectives to pick features
#Clustering objective: Booking Behaviour segmentation so relevant features would be those  that have to do with booking time, guests, stay, etc...
#So features that would leak future status of booking where removed
#AssignedRoom was removed because a customer my reserve a room but eventually be assigned another
#ADR wa removed because we want to discover booking behaviour independantly of room price
#Country was removed has a large no. of possible categories (high cardinality),one-hot encoding would add many columns increasing dimensionality
#We kept PreviousCancellations because we already know how many times the guest canceled before
#We removed IsCanceled because we don't know yet if the guest will cancel this booking
SOURCE_FEATURES = [
    "LeadTime",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

# --- How we get 8 features from 11 columns ---
# The model uses compact, interpretable derived features rather than allowing
# weekend/weekday nights or adult/child counts to receive duplicated influence.
#We went from 11 features to 8 by combining the nights and combining the guest counts
#With TotalGuests we count 2 adults and 2 children the same as 4 adults
MODEL_FEATURES = [
    "LeadTime",
    "TotalNights",
    "TotalGuests",
    "IsRepeatedGuest",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

# --- Which features need a log ---
# Log1p reduces the leverage of long-tailed count variables before Euclidean
# distance is calculated. Binary and small bounded counts remain untransformed.
#We use log(1+x) so very large numbers don't affect the groups too much
#We add 1 because LeadTime can be 0 for same day bookings and we can't take log(0)
LOG_FEATURES = [
    "LeadTime",
    "TotalNights",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
]
#We only scale these 4 features since they're small counts or just 0 and 1
LINEAR_FEATURES = [
    "TotalGuests",
    "IsRepeatedGuest",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests",
]

# --- What we leave out and why ---
# This explicit audit inventory explains why every unused H2 source variable is
# outside the baseline. Outcome/future fields are separated from benign fields
# excluded only to keep the initial segmentation focused and interpretable.
#Out of 31 columns we kept 11 and listed why we removed the other 20 below
#We use SOURCE_FEATURES to pick the 11 columns we want
#We removed ReservationStatus and its date because they can tell us how the booking ended
#We removed BookingChanges because the guest can make changes later
#We removed DaysInWaitingList because we don't know yet how long the guest will wait
#We removed DepositType because we weren't sure when the hotel recorded it
LEAKAGE_EXCLUSIONS = {
    "IsCanceled": "Final cancellation outcome.",
    "ReservationStatus": "Final reservation outcome.",
    "ReservationStatusDate": "Date on which the final status was recorded.",
    "AssignedRoomType": "Ultimate room assignment can occur after booking creation.",
    "BookingChanges": "Cumulative amendments before check-in or cancellation.",
    "DaysInWaitingList": "Completed waiting duration is not known at booking creation.",
    "ADR": "Price/outcome field reserved for regression; it could dominate segment identity.",
    "DepositType": "Payment-related state and timing are not verified at booking creation.",
}
# --- What we left for later experiments ---
#We left out the following features to keep our first experiment simple
#We kept how early the guest booked and left out the year, month, week and day of arrival
#We left out Meal and ReservedRoomType because we'd have to turn the different choices into numbers first
#We left out MarketSegment and DistributionChannel because we weren't grouping guests by how they booked
#We left out CustomerType so we could find our own groups
#Agent and Company are just IDs so agent 10 and agent 11 aren't necessarily similar
FOCUS_EXCLUSIONS = {
    "ArrivalDateYear": "Calendar field omitted from the compact behavioural baseline.",
    "ArrivalDateMonth": "Calendar field omitted from the compact behavioural baseline.",
    "ArrivalDateWeekNumber": "Calendar field omitted from the compact behavioural baseline.",
    "ArrivalDateDayOfMonth": "Calendar field omitted from the compact behavioural baseline.",
    "Meal": "Categorical preference deferred to later mixed-feature experiments.",
    "Country": "High-cardinality geography deferred to later experiments.",
    "MarketSegment": "Business-source category deferred to later mixed-feature experiments.",
    "DistributionChannel": "Business-source category deferred to later experiments.",
    "ReservedRoomType": "Room category deferred to later mixed-feature experiments.",
    "Agent": "High-cardinality identifier-like field excluded from this baseline.",
    "Company": "High-cardinality identifier-like field excluded from this baseline.",
    "CustomerType": "Categorical field deferred to later mixed-feature experiments.",
}

# --- How we recognize missing values ---
#We use these to tell when a value is missing since 0 already means none
MISSING_MARKERS = {"", "NA", "N/A", "NAN", "NULL", "NONE", "?"}


# --- Read the training bookings ---
def load_training_frame() -> pd.DataFrame:
    """Load only the shared training split and preserve literal text markers."""
    #We read everything as text first so we can decide which values are missing
    #dtype=str keeps values like "2" as text until we check them
    #keep_default_na=False lets us decide which words like NA mean missing
    return pd.read_csv(TRAIN_INPUT, dtype=str, keep_default_na=False)


# --- Check the input columns ---
def prepare_clustering_inputs(raw: pd.DataFrame) -> pd.DataFrame:
    """Validate source counts without estimating Children or deriving guest totals."""
    #We check if any column name is repeated or if a column we need is missing
    if raw.columns.duplicated().any():
        raise ValueError("Clustering inputs must not contain duplicate column names")
    #We subtract the columns we have from the ones we need to see which ones are missing
    missing = sorted(set(SOURCE_FEATURES) - set(raw.columns))
    #If the whole Adults column is missing we stop here even before checking individual bookings
    if missing:
        raise ValueError(f"Missing clustering source features: {missing}")

    # --- Convert text to numbers ---
    #We keep the same row numbers so we know which booking each row belongs to
    numeric = pd.DataFrame(index=raw.index)
    #Each time through the loop we check one column for all bookings
    for column in SOURCE_FEATURES:
        #We remove extra spaces and treat na and NA the same
        text = raw[column].astype("string").str.strip()
        #isna() checks for missing values and isin() checks if the text matches any of our missing markers
        #| means either check is enough to mark the value as missing
        absent = text.isna() | text.str.upper().isin(MISSING_MARKERS)
        #parse_child_counts turns child counts into numbers and leaves missing ones as NaN
        #With errors="coerce" Python gives us NaN if it can't turn text into a number
        #mask(absent) replaces markers like ? with NaN so we can convert the rest to numbers
        parsed = (parse_child_counts(text) if column == "Children" else
                  pd.to_numeric(text.mask(absent), errors="coerce").astype(float))
        # --- Catch invalid counts ---
        #We reject values like "two" because we expected a number or a missing value
        #We also check that none of the values are infinity
        #~absent means the original value was not marked as missing
        #& means both checks on that side of the | have to be true
        invalid = (~absent & parsed.isna()) | (parsed.notna() & ~np.isfinite(parsed))
        #any() stops us if even one booking has a bad value in this column
        if invalid.any():
            raise ValueError(f"Invalid numeric values in clustering feature {column}")
        #We use mod(1) to check for fractions since we can't have 2.5 guests
        #dropna() skips missing values just for this check so we keep the bookings for later
        if (parsed.dropna() < 0).any() or parsed.dropna().mod(1).ne(0).any():
            raise ValueError(f"{column} must contain nonnegative whole numbers")
        #We save the checked numbers in the new table before moving to the next column
        numeric[column] = parsed

    # --- Check which values can be missing ---
    # Only Children may be missing. Its median is fitted by the feature builder.
    #We leave Children out of this check only because we know how to fill it in later
    #isna().sum() counts the missing values in each of the other columns
    unexpected_missing = numeric.drop(columns="Children").isna().sum()
    if unexpected_missing.any():
        #gt(0) keeps only columns with missing values so the error tells us what to fix
        details = unexpected_missing[unexpected_missing.gt(0)].to_dict()
        raise ValueError(f"Unexpected clustering missing values: {details}")
    #0 means it's the guest's first visit and 1 means they've been here before
    #all() checks that every booking has one of the two allowed values
    if not numeric["IsRepeatedGuest"].isin([0, 1]).all():
        raise ValueError("IsRepeatedGuest must be binary 0/1")
    #The colon in loc means all rows and SOURCE_FEATURES picks the 11 columns in our chosen order
    return numeric.loc[:, SOURCE_FEATURES]


# --- Add up nights and guests ---
def _derive_features(numeric: pd.DataFrame) -> pd.DataFrame:
    """Calculate totals only after Children has been estimated."""
    features = pd.DataFrame(index=numeric.index)
    #We copy LeadTime as it is here because we apply the log and scaling later
    features["LeadTime"] = numeric["LeadTime"]
    #We add weekend nights and weekday nights to get the planned length of the stay
    features["TotalNights"] = (
        numeric["StaysInWeekendNights"] + numeric["StaysInWeekNights"]
    )
    #axis=1 means we add across one row so we only count guests in the same booking
    #min_count=3 means we need Adults, Children and Babies to calculate the total
    features["TotalGuests"] = numeric[["Adults", "Children", "Babies"]].sum(
        axis=1, min_count=3
    )
    #We start at index 3 because we already filled in the first 3 features
    for column in MODEL_FEATURES[3:]:
        features[column] = numeric[column]
    #We return 8 columns in the same order as MODEL_FEATURES and keep one row per booking
    return features.loc[:, MODEL_FEATURES]


# --- Prepare bookings with complete guest counts ---
#We can use this shortcut if every booking already has a child count
def prepare_clustering_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Derive features for complete inputs; missing Children needs a fitted builder."""
    numeric = prepare_clustering_inputs(raw)
    #If Children is missing we need to learn the median first using ClusteringFeatureBuilder
    if numeric["Children"].isna().any():
        raise ValueError("Missing Children requires a fitted ClusteringFeatureBuilder")
    return _derive_features(numeric)


# --- Handle missing children before counting guests ---
#Originally we filled in TotalGuests which could give us 2 guests even if we knew there were 4 adults
#After the edit we fill in Children first so we still count all the adults and babies
#Our K-Means pipeline uses this class so it can learn the median before adding up the guests
class ClusteringFeatureBuilder(TransformerMixin, BaseEstimator):
    """Estimate Children using training data, then preserve known guest counts."""

    # --- Learn the median child count ---
    #X is the table of bookings and y is optional because clustering has no target to learn
    def fit(self, X, y=None):
        numeric = prepare_clustering_inputs(X)
        #fit finds the median of the Children column in the training data, ignoring missing values. Ours was 0
        #The double brackets keep Children as a table with one column for the imputer
        #We save the fitted imputer in self so transform can use the same median later
        self.child_imputer_ = TrainingMedianImputer().fit(numeric[["Children"]])
        #We save the column names and how many columns we started with
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = len(X.columns)
        #We return the fitted builder here and get the actual table of features when we call transform
        return self

    # --- Fill the gaps and calculate the totals ---
    #We use the median we already learned even if the next set of bookings has a different median
    def transform(self, X):
        #We check that fit has already saved the imputer before we continue
        check_is_fitted(self, "child_imputer_")
        numeric = prepare_clustering_inputs(X)
        #transform replaces missing child counts with the median we got from fit
        #[:, 0] means we take all the rows from the first column
        #Example with a missing child count and our median of 0 gives us 4 adults + 0 children + 1 baby = 5 guests
        numeric["Children"] = self.child_imputer_.transform(numeric[["Children"]])[:, 0]
        #Now that every booking has a child count we can add up Adults, Children and Babies
        features = _derive_features(numeric)
        #We check that TotalGuests isn't less than Adults + Babies
        known_guests = numeric["Adults"] + numeric["Babies"]
        #lt means less than so 2 total guests for a booking with 4 adults would give an error
        if features["TotalGuests"].lt(known_guests).any():
            raise RuntimeError("TotalGuests cannot be smaller than known Adults + Babies")
        return features

    # --- Return the final feature names ---
    #We get the names of the 8 features we ended up with
    def get_feature_names_out(self, input_features=None):
        #We check that fit has already saved the imputer before we continue
        check_is_fitted(self, "child_imputer_")
        return np.asarray(MODEL_FEATURES, dtype=object)


# --- Set up the log and scaling steps ---
#This function sets up the steps and the pipeline learns the averages when we fit it on training data
def build_preprocessor() -> ColumnTransformer:
    """Transform complete derived features; guest totals are never imputed."""
    #For these 4 features we take log(1+x) first and then scale them
    #StandardScaler subtracts the average and divides by the standard deviation for each feature that varies
    #We scale the numbers so days don't count more than guests just because the numbers are bigger
    log_pipeline = Pipeline([
        #FunctionTransformer lets us use np.log1p as a step in the pipeline
        #one-to-one means each column going in gives us one column back
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        #A scaled value of 0 means the value equals the training average for that column
        ("scaler", StandardScaler()),
    ])
    #For the other 4 features we skip the log and only scale them
    linear_pipeline = Pipeline([
        #A scaled value of 0 means the value equals the training average for that column
        ("scaler", StandardScaler()),
    ])
    # --- Join the two sets of features ---
    #ColumnTransformer sends each group of columns through its own steps then puts them back together
    #remainder="drop" means we leave out any extra columns
    #verbose_feature_names_out=False keeps names like LeadTime instead of log_counts__LeadTime
    return ColumnTransformer([
        #log_counts is the name of this step and LOG_FEATURES tells it which 4 columns to use
        ("log_counts", log_pipeline, LOG_FEATURES),
        #We join the 4 log columns and the 4 directly scaled columns to give K-Means 8 numbers per booking
        ("linear_counts", linear_pipeline, LINEAR_FEATURES),
    ], remainder="drop", verbose_feature_names_out=False)
