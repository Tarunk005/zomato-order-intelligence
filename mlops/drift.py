"""Drift detection: two-sample KS test and Population Stability Index (PSI)."""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
MODEL_FEATURES = {"items", "order_value_inr", "distance_km", "rider_load", "promo_used"}  # prep_time_min excluded
WEATHER_CATS = ["clear", "rain", "heavy_rain", "missing"]
EPS = 1e-4


def _psi(expected_counts, actual_counts):
    e = expected_counts / expected_counts.sum()
    a = actual_counts / actual_counts.sum()
    e = np.where(e == 0, EPS, e)
    a = np.where(a == 0, EPS, a)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(ref, cur, bins=10):
    """Edges = reference quantiles; duplicate edges dropped; returns (psi, n_bins_used)."""
    ref, cur = pd.Series(ref).dropna().values, pd.Series(cur).dropna().values
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    n_bins = len(edges) - 1
    if n_bins <= 1:
        return 0.0, max(n_bins, 1)           # a single bin has PSI 0 by definition
    inner = edges[1:-1]
    r = np.bincount(np.digitize(ref, inner), minlength=n_bins)
    c = np.bincount(np.digitize(cur, inner), minlength=n_bins)
    return _psi(r.astype(float), c.astype(float)), n_bins


def psi_categorical(ref, cur, cats=WEATHER_CATS):
    r = pd.Series(ref).fillna("missing").value_counts().reindex(cats, fill_value=0).values.astype(float)
    c = pd.Series(cur).fillna("missing").value_counts().reindex(cats, fill_value=0).values.astype(float)
    return _psi(r, c)


def status(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def drift_table(ref, cur):
    rows = []
    for c in NUMERIC:
        ks = ks_2samp(ref[c].dropna(), cur[c].dropna())
        psi, nb = psi_numeric(ref[c], cur[c])
        rows.append({"feature": c, "model feature": "yes" if c in MODEL_FEATURES else "not a model feature",
                     "KS statistic": ks.statistic, "KS p-value": ks.pvalue, "PSI bins": nb, "PSI": psi,
                     "status": status(psi)})
    pw = psi_categorical(ref["weather"], cur["weather"])
    rows.append({"feature": "weather (4 categories incl. missing)", "model feature": "yes", "KS statistic": np.nan,
                 "KS p-value": np.nan, "PSI bins": 4, "PSI": pw, "status": status(pw)})
    return pd.DataFrame(rows)


def shifted_copy(test, seed=42, heavy_share=0.25, add_km=4.0):
    """distance + 4 km; relabel random non-heavy_rain rows (missing included) until heavy_rain = 25% of rows."""
    s = test.copy()
    s["distance_km"] = s["distance_km"] + add_km
    target = int(round(heavy_share * len(s)))
    current = int((s["weather"] == "heavy_rain").sum())
    pool = s.index[s["weather"] != "heavy_rain"].values
    rng = np.random.default_rng(seed)
    chosen = rng.choice(pool, target - current, replace=False)
    s.loc[chosen, "weather"] = "heavy_rain"
    return s, current, target, len(chosen)
