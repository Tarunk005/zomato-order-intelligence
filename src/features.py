"""Feature engineering shared by training (Part B) and serving (Part E).

build_features is the FIRST step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}), so the
training-set restaurant frequency counts travel inside the pickled pipeline and are
never recomputed from new data.
"""
import hashlib
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"

# Leak-free feature set used by BOTH the ETA and the cancellation models (see the leakage register).
# prep_time_min is EXCLUDED (the realised kitchen time is only known after cooking);
# rider_load is KEPT (the dispatcher knows the rider's current queue when the order is placed).
NUM_FEATURES = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used",
                "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "is_peak",
                "restaurant_freq", "dist_x_rain"]
CAT_FEATURES = ["weather", "city", "payment_mode", "cuisine", "distance_band"]
FEATURES = NUM_FEATURES + CAT_FEATURES
# raw request / CSV columns the pipeline needs as input
RAW_INPUTS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
              "rider_load", "weather", "payment_mode", "promo_used"]
DIST_BINS = [0, 3, 7, np.inf]
DIST_LABELS = ["short", "medium", "long"]


@lru_cache(maxsize=1)
def _restaurants():
    return pd.read_csv(RESTAURANTS_PATH)[["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]]


def build_features(df, freq_counts):
    """Raw order rows -> model feature frame (no target information used anywhere)."""
    out = df[RAW_INPUTS].copy().reset_index(drop=True)
    out["restaurant_id"] = out["restaurant_id"].astype(int)
    out = out.merge(_restaurants(), on="restaurant_id", how="left")                     # (a) join
    hour = pd.to_datetime(out["order_ts"]).dt.hour                                     # (b) hour
    out["is_peak"] = hour.between(19, 21).astype(int)                                  # (b) peak 19-21
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)                                    # (c) cyclical
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(lambda r: freq_counts.get(int(r), 0)).astype(float)  # (d)
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    out["dist_x_rain"] = out["distance_km"].astype(float) * rain                       # (e) interaction
    band = pd.cut(out["distance_km"].astype(float), bins=DIST_BINS, labels=DIST_LABELS, right=False)
    out["distance_band"] = band.astype(object).where(band.notna(), "missing")          # (e) binned
    for c in ["distance_km", "rider_load", "items", "order_value_inr", "promo_used"]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(float)
    out["weather"] = out["weather"].astype(object).where(out["weather"].notna(), "missing")
    return out[FEATURES]


def freq_counts_from(train):
    """{restaurant_id: number of training orders}; uses no target."""
    return {int(k): int(v) for k, v in train["restaurant_id"].value_counts().to_dict().items()}


def make_preprocessor(linear):
    """Linear-family models: drop='first' (full rank with an intercept); trees keep full one-hot."""
    ohe = OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore", sparse_output=False)
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="missing")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUM_FEATURES), ("cat", cat, CAT_FEATURES)])


def make_pipeline(model, freq_counts, linear, sampler=None):
    steps = [("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
             ("prep", make_preprocessor(linear))]
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline
        return ImbPipeline(steps + [("sampler", sampler), ("model", model)])
    return Pipeline(steps + [("model", model)])


def eta_val_split(train):
    """THE single ETA validation split (80/20 of the training set, seed 42), reused everywhere in Stage 1."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_split():
    return pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
