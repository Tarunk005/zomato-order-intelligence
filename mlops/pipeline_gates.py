"""Release gates. Exit status 0 = all gates pass, 1 = at least one gate failed.
Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train data/train.csv] [--min-minority 0.05]
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.features import FEATURES

EXPECTED_N_RAW_FEATURES = len(FEATURES)


def data_gate(train, pipe, min_minority=0.05):
    reasons = []
    feats = pipe[0].transform(train)                       # build_features output (model inputs)
    X = pipe[:-1].transform(train)                         # after the pipeline's imputation / encoding
    X = X.toarray() if hasattr(X, "toarray") else np.asarray(X, dtype=float)
    if np.isnan(X).any():
        reasons.append(f"{int(np.isnan(X).sum())} missing values remain after the pipeline's imputation")
    expected_cols = len(pipe.named_steps["prep"].get_feature_names_out())
    if feats.shape[1] != EXPECTED_N_RAW_FEATURES or X.shape[1] != expected_cols:
        reasons.append(f"feature count {feats.shape[1]}/{X.shape[1]} != expected {EXPECTED_N_RAW_FEATURES}/{expected_cols}")
    if not set(pd.unique(train["cancelled"])) <= {0, 1}:
        reasons.append(f"target 'cancelled' is not binary: {sorted(pd.unique(train['cancelled']))[:5]}")
    const = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    if const:
        reasons.append(f"constant feature(s): {const}")
    share = float(train["cancelled"].value_counts(normalize=True).min())
    if share < min_minority:
        reasons.append(f"minority-class share {share:.4f} < {min_minority}")
    return not reasons, reasons, {"minority_share": round(share, 4), "n_features": int(feats.shape[1]),
                                   "n_encoded_columns": int(X.shape[1])}


def model_gate(test, eta, cancel, train):
    reasons = []
    y = test["delivery_time_min"].values
    rmse = float(np.sqrt(np.mean((y - eta.predict(test)) ** 2)))
    base = float(np.sqrt(np.mean((y - train["delivery_time_min"].mean()) ** 2)))
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.3f} is not 30% below baseline {base:.3f}")
    p = cancel.predict_proba(test)[:, 1]
    if np.isnan(p).any():
        reasons.append("cancel probabilities contain NaN")
    pr_auc = float(average_precision_score(test["cancelled"], np.nan_to_num(p)))
    pos = float(test["cancelled"].mean())
    if pr_auc < 2 * pos:
        reasons.append(f"cancel PR-AUC {pr_auc:.4f} < 2 x positive rate {2 * pos:.4f}")
    return not reasons, reasons, {"eta_rmse": round(rmse, 3), "baseline_rmse": round(base, 3),
                                   "cancel_pr_auc": round(pr_auc, 4), "positive_rate": round(pos, 4)}


def output_gate(test, eta, cancel, threshold):
    reasons = []
    labels = (cancel.predict_proba(test)[:, 1] >= threshold).astype(int)
    if not set(np.unique(labels)) <= {0, 1}:
        reasons.append("cancel labels outside {0, 1}")
    e = eta.predict(test)
    if not (e > 0).all():
        reasons.append(f"{int((e <= 0).sum())} ETA predictions are not positive")
    return not reasons, reasons, {"labels": sorted(map(int, np.unique(labels))), "eta_min": round(float(e.min()), 3)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority", type=float, default=0.05,
                    help="configurable: relaxed for naturally rare events")
    a = ap.parse_args(argv)
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
    thr = json.load(open("models/cancel_threshold.json"))["threshold"]
    ok_all = True
    for name, (ok, reasons, info) in [("data", data_gate(train, cancel, a.min_minority)),
                                      ("model", model_gate(test, eta, cancel, train)),
                                      ("output", output_gate(test, eta, cancel, thr))]:
        ok_all &= ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name} gate {json.dumps(info)}")
        for r in reasons:
            print(f"    reason: {r}")
    print("RESULT:", "ALL GATES PASSED" if ok_all else "RELEASE BLOCKED")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
