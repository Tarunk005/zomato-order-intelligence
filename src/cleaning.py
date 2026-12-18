"""Cleaning, outlier flagging and train-only imputation for the order data (Part A).

clean_orders applies the four cleaning steps in order and records, after each
step, the row count and the number of missing cells across the four columns
that can be missing (distance_km, prep_time_min, rider_load, weather).
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path=RAW_PATH):
    """Keep the text NA in weather as text until cleaning step 2; empty cells load as NaN."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def missing_cells(df):
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df, note):
    log.append({"step": step, "rows": len(df), "missing_cells": missing_cells(df), "note": note})


def parse_order_ts(s):
    """Parse the two timestamp formats, each with its own explicit format string."""
    s = s.astype(str).str.strip()
    year_first = s.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = s.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[year_first] = pd.to_datetime(s[year_first], format="%Y-%m-%d %H:%M")
    out[day_first] = pd.to_datetime(s[day_first], format="%d/%m/%Y %H:%M")
    return out


def parse_value(s):
    """'INR 1,240' -> 1240.0 ; '1240.0' -> 1240.0"""
    return pd.to_numeric(s.astype(str).str.replace("INR", "", regex=False)
                         .str.replace(",", "", regex=False).str.strip(), errors="raise").astype(float)


def clean_orders(df, log=None):
    """Apply cleaning steps 1-4 in order. Returns the cleaned frame; appends to `log` if given."""
    log = [] if log is None else log
    _log(log, "raw", df, "loaded with keep_default_na=False, na_values=['']")

    # step 1: exact duplicates
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1. remove exact duplicates", df, "drop_duplicates(keep='first')")

    # step 2: standardise strings
    df = df.copy()
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log(log, "2. standardise strings", df, "strip, title-case city, Bangalore->Bengaluru, weather 'NA'->missing")

    # step 3: correct types
    df["order_value_inr"] = parse_value(df["order_value_inr"])
    df["order_ts"] = parse_order_ts(df["order_ts"])
    _log(log, "3. correct types", df, "order_value_inr -> float; order_ts parsed with two explicit formats")

    # step 4: impossible values (NaN distance is kept: it is missing, not impossible)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~bad].reset_index(drop=True)
    _log(log, "4. remove impossible values", df, "items == 0 or distance_km < 0")
    return df


def assert_clean(df):
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 present"
    d = df["distance_km"].dropna()
    assert (d > 0).all(), "non-positive distance present"
    assert df["order_ts"].notna().all(), "unparsed timestamps"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr not numeric"
    return True


def iqr_fences(series):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


def flag_outliers(train, test):
    """Fences from the training set only, applied to both; rows are kept, not removed or capped."""
    lo, hi = iqr_fences(train["order_value_inr"])
    out = []
    for df in (train, test):
        df = df.copy()
        df["is_value_outlier"] = (~df["order_value_inr"].between(lo, hi)).astype(int)
        out.append(df)
    return out[0], out[1], (float(lo), float(hi))


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) learned on the training set only."""
    values = {c: float(train[c].median()) for c in NUMERIC_IMPUTE}
    values["weather"] = train["weather"].mode().iloc[0]
    tr, te = train.fillna(values), test.fillna(values)
    assert tr.isna().sum().sum() == 0 and te.isna().sum().sum() == 0, "missing values remain after imputation"
    return tr, te, values
