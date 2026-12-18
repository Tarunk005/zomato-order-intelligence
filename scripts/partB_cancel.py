"""Part B Stage 2: cancellation-risk classifier (rare positive class, cost-based threshold).
Run: PYTHONPATH=. python scripts/partB_cancel.py
The test set is only used to report figures after every choice (approach, threshold) has been made on training CV.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import SEED, freq_counts_from, load_split, make_pipeline, sha256_file
from src.reporting import md_table

np.random.seed(SEED)
FN_COST, FP_COST = 120, 15
train, test = load_split()
y_tr, y_te = train.cancelled.values, test.cancelled.values
fc = freq_counts_from(train)
skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
md = []
L = md.append
spw = float((y_tr == 0).sum() / (y_tr == 1).sum())


def cost_per_1000(y, p, t):
    pred = (p >= t).astype(int)
    fn = int(((pred == 0) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
    return (FN_COST * fn + FP_COST * fp) / len(y) * 1000


def metrics_at(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return dict(threshold=t, cost_per_1000=cost_per_1000(y, p, t), recall=recall_score(y, pred, zero_division=0),
                precision=precision_score(y, pred, zero_division=0), TN=tn, FP=fp, FN=fn, TP=tp)


# ------------------------------------------------------------- 9. framing + imbalance
counts = pd.DataFrame({"set": ["train", "test"], "not cancelled (0)": [(y_tr == 0).sum(), (y_te == 0).sum()],
                       "cancelled (1)": [(y_tr == 1).sum(), (y_te == 1).sum()],
                       "positive rate": [y_tr.mean(), y_te.mean()]})
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_tr)
dummy_acc = (dummy.predict(test) == y_te).mean()
noskill_pr = y_te.mean()
print(f"positives train {y_tr.sum()} / test {y_te.sum()}; dummy accuracy {dummy_acc:.4f}; no-skill PR-AUC {noskill_pr:.4f}")

# ------------------------------------------------------------- 10. leakage demonstration
leak_num = ["distance_km", "rider_load", "items", "order_value_inr", "promo_used", "refund_issued", "delivery_time_min"]
leak_cat = ["weather", "payment_mode", "city"]
leak_pipe = Pipeline([("prep", ColumnTransformer([
    ("num", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), leak_num),
    ("cat", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="missing")),
                      ("o", OneHotEncoder(drop="first", handle_unknown="ignore"))]), leak_cat)])),
    ("model", LogisticRegression(max_iter=2000))]).fit(train, y_tr)
leak_auc = roc_auc_score(y_te, leak_pipe.predict_proba(test)[:, 1])
print(f"LEAKY logistic regression (with refund_issued, delivery_time_min) test ROC-AUC = {leak_auc:.4f}")

# ------------------------------------------------------------- 11. logistic regression
lr = make_pipeline(LogisticRegression(max_iter=2000), fc, linear=True).fit(train, y_tr)
p_lr = lr.predict_proba(test)[:, 1]; c_lr = lr.predict(test)
cm = confusion_matrix(y_te, c_lr); tn, fp, fn, tp = cm.ravel()
prec_h = tp / (tp + fp) if tp + fp else 0.0
rec_h = tp / (tp + fn)
f1_h = 2 * prec_h * rec_h / (prec_h + rec_h) if prec_h + rec_h else 0.0
assert abs(prec_h - precision_score(y_te, c_lr, zero_division=0)) < 1e-12
assert abs(rec_h - recall_score(y_te, c_lr)) < 1e-12
assert abs(f1_h - f1_score(y_te, c_lr, zero_division=0)) < 1e-12
print(f"LR default @0.5: TN={tn} FP={fp} FN={fn} TP={tp}; hand precision={prec_h:.4f} recall={rec_h:.4f} f1={f1_h:.4f} == sklearn")
five = pd.DataFrame({"order_id": test.order_id.values[:5], "actual": y_te[:5], "predicted class (0.5)": c_lr[:5],
                     "P(cancel)": p_lr[:5]})
lrw = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), fc, linear=True).fit(train, y_tr)
c_lrw = lrw.predict(test)
cmw = confusion_matrix(y_te, c_lrw)
lr_rows = pd.DataFrame([
    ["default", *cm.ravel(), precision_score(y_te, c_lr, zero_division=0), recall_score(y_te, c_lr), f1_score(y_te, c_lr, zero_division=0)],
    ["class_weight='balanced'", *cmw.ravel(), precision_score(y_te, c_lrw), recall_score(y_te, c_lrw), f1_score(y_te, c_lrw)]],
    columns=["logistic regression @0.5", "TN", "FP", "FN", "TP", "precision", "recall", "F1"])
print(lr_rows.round(4).to_string(index=False))

# ------------------------------------------------------------- 12. five approaches, same stratified folds
approaches = {
    "(a) LR default": make_pipeline(LogisticRegression(max_iter=2000), fc, linear=True),
    "(b) LR class weights": make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), fc, linear=True),
    "(c) LR + SMOTE (imblearn, train folds only)": make_pipeline(LogisticRegression(max_iter=2000), fc, linear=True,
                                                                 sampler=SMOTE(random_state=SEED)),
    "(d) RF class weights": make_pipeline(RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced",
                                                                 random_state=SEED, n_jobs=-1), fc, linear=False),
    "(e) XGB scale_pos_weight": make_pipeline(XGBClassifier(scale_pos_weight=spw, n_estimators=300, max_depth=3,
                                                            learning_rate=0.05, random_state=SEED, n_jobs=4,
                                                            eval_metric="logloss"), fc, linear=False),
}
print("SMOTE pipeline structure:", [n for n, _ in approaches["(c) LR + SMOTE (imblearn, train folds only)"].steps])
rows = []
for name, pipe in approaches.items():
    r = cross_validate(pipe, train, y_tr, cv=skf, scoring={"precision": "precision", "recall": "recall", "f1": "f1",
                       "pr_auc": "average_precision", "roc_auc": "roc_auc"})
    rows.append({"approach": name, "precision": r["test_precision"].mean(), "recall": r["test_recall"].mean(),
                 "f1": r["test_f1"].mean(), "pr_auc": r["test_pr_auc"].mean(), "pr_auc_fold_std": r["test_pr_auc"].std(),
                 "roc_auc": r["test_roc_auc"].mean()})
    print(f"{name:45s} PR-AUC {rows[-1]['pr_auc']:.4f} ± {rows[-1]['pr_auc_fold_std']:.4f}  ROC {rows[-1]['roc_auc']:.4f}")
cv_table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)
best_name = cv_table.approach[0]
gap = cv_table.pr_auc[0] - cv_table.pr_auc[1]
near_tie = gap < cv_table.pr_auc_fold_std[0]
print(f"best by mean CV PR-AUC: {best_name} (gap to 2nd {gap:.4f}; near-tie={near_tie})")

# ------------------------------------------------------------- 13. decision tree + pruning + Gini by hand
prep_tree = make_pipeline(DecisionTreeClassifier(), fc, linear=False)[:-1].fit(train)
Xt_tr, Xt_te = prep_tree.transform(train), prep_tree.transform(test)
tnames = list(prep_tree[-1].get_feature_names_out())
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xt_tr, y_tr)
pruned = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50, random_state=SEED).fit(Xt_tr, y_tr)
tree_rows = []
for nm, t in [("unpruned (no depth limit)", full_tree), ("pruned (max_depth=4, min_samples_leaf=50)", pruned)]:
    a = average_precision_score(y_tr, t.predict_proba(Xt_tr)[:, 1]); b = average_precision_score(y_te, t.predict_proba(Xt_te)[:, 1])
    tree_rows.append([nm, t.get_depth(), t.get_n_leaves(), a, b, a - b])
tree_table = pd.DataFrame(tree_rows, columns=["tree", "depth", "leaves", "train PR-AUC", "test PR-AUC", "gap"])
props = np.bincount(y_tr) / len(y_tr)
gini_hand = 1 - np.sum(props ** 2)
assert abs(gini_hand - full_tree.tree_.impurity[0]) < 1e-9
print(f"root Gini by hand {gini_hand:.10f} == sklearn {full_tree.tree_.impurity[0]:.10f}")
print(tree_table.round(4).to_string(index=False))
rules = export_text(pruned, feature_names=tnames, max_depth=4)

# ------------------------------------------------------------- 14. threshold by business cost (train OOF only)
best_pipe = approaches[best_name]
oof = cross_val_predict(best_pipe, train, y_tr, cv=skf, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame([metrics_at(y_tr, oof, t) for t in grid])
thr = float(sweep.loc[sweep.cost_per_1000.idxmin(), "threshold"])
print(f"cost-optimal threshold on training OOF = {thr:.2f} (OOF cost {sweep.cost_per_1000.min():.1f} INR/1000)")
final = best_pipe.fit(train, y_tr)
p_te = final.predict_proba(test)[:, 1]
test_cmp = pd.DataFrame([metrics_at(y_te, p_te, thr), metrics_at(y_te, p_te, 0.5)])
test_pr_auc = average_precision_score(y_te, p_te)
test_roc = roc_auc_score(y_te, p_te)
print(test_cmp.round(4).to_string(index=False))
print(f"test PR-AUC {test_pr_auc:.4f}, ROC-AUC {test_roc:.4f}")
os.makedirs("models", exist_ok=True)
json.dump({"threshold": thr, "model": best_name, "chosen_on": "training out-of-fold probabilities (StratifiedKFold 5, seed 42)",
           "fn_cost_inr": FN_COST, "fp_cost_inr": FP_COST, "oof_cost_per_1000": float(sweep.cost_per_1000.min())},
          open("models/cancel_threshold.json", "w"), indent=1)
np.save("models/cancel_oof_best.npy", oof)  # used by Part E oversight bands (training-only)

# ------------------------------------------------------------- 15. SHAP on XGBoost
xgb_pipe = final if "XGB" in best_name else approaches["(e) XGB scale_pos_weight"].fit(train, y_tr)
xprep, xgb = xgb_pipe[:-1], xgb_pipe[-1]
Xs_te = xprep.transform(test)
xnames = list(xprep[-1].get_feature_names_out())
explainer = shap.TreeExplainer(xgb)
sv = explainer.shap_values(Xs_te)
base = float(np.ravel(explainer.expected_value)[0])
glob = pd.Series(np.abs(sv).mean(axis=0), index=xnames).sort_values(ascending=False).head(5)
margin = xgb.predict(Xs_te, output_margin=True)
px = xgb.predict_proba(Xs_te)[:, 1]
order = np.argsort(px)
picks = {"highest risk": order[-1], "median risk": order[len(order) // 2], "lowest risk": order[0]}
local_rows, local_text = [], []
for lab, i in picks.items():
    assert abs(base + sv[i].sum() - margin[i]) < 1e-4, "SHAP additivity failed"
    top = pd.Series(sv[i], index=xnames).reindex(pd.Series(sv[i]).abs().sort_values(ascending=False).index.map(lambda j: xnames[j])).head(3)
    local_rows.append([lab, int(test.order_id.values[i]), px[i], base, margin[i], base + sv[i].sum(),
                       "; ".join(f"{k} {v:+.3f}" for k, v in top.items())])
    print(f"SHAP {lab}: order {test.order_id.values[i]} base {base:.4f} + sum {sv[i].sum():.4f} = {base + sv[i].sum():.4f} vs margin {margin[i]:.4f}")
    local_text.append((lab, test.iloc[i], px[i], top))

# ------------------------------------------------------------- 16. save
joblib.dump(final, "models/cancel_pipeline.joblib", compress=3)
size_kb = os.path.getsize("models/cancel_pipeline.joblib") / 1e3
assert size_kb < 25000
sha = sha256_file("models/cancel_pipeline.joblib")
print(f"saved models/cancel_pipeline.joblib ({size_kb:.1f} KB) sha256={sha}; first step = {final.steps[0][0]}")

# ------------------------------------------------------------- report
L("# Part B, Stage 2 — Cancellation-risk classifier\n")
L("All numbers are printed by `scripts/partB_cancel.py`. Costs: missed cancellation (FN) = INR 120 (wasted rider "
  "dispatch); false alarm (FP) = INR 15 (proactive confirmation call).\n")
L("## 9. Framing and imbalance\n")
L("Positive class = `cancelled == 1` (the order is cancelled before delivery). Predicted at order time.\n")
L(md_table(counts))
L(f"\n- Accuracy of a 'never cancelled' dummy on test: **{dummy_acc:.4f}**.\n- No-skill PR-AUC = positive rate = **{noskill_pr:.4f}**.\n")
L("Accuracy is misleading because the dummy already scores ~93% while catching zero cancellations, and ROC-AUC is "
  "flattered by the huge pool of easy true negatives (the false-positive rate stays small even when false alarms "
  "outnumber real catches). Precision-recall AUC focuses only on how well the positives are ranked and what share of "
  "flags are real, which is exactly the operational question for a rare event.\n")
L("## 10. Leakage audit\n")
L(f"A plain logistic regression that includes `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = {leak_auc:.4f}** "
  "— suspiciously perfect. `refund_issued` is written after the outcome (every cancelled order is refunded), and "
  "`delivery_time_min` only exists once the order has been delivered; neither is known when the order is placed. "
  "Both are removed; everything below uses the leak-free feature set of `src/features.py`.\n")
L(md_table(pd.DataFrame([
    ["refund_issued", "excluded", "recorded after the outcome; = 1 for every cancellation (demonstrated above)"],
    ["delivery_time_min", "excluded", "the Stage 1 target; observed only after delivery"],
    ["order_id, customer_id", "excluded", "identifiers"],
    ["cancelled", "target", "—"],
    ["prep_time_min", "excluded (same as Stage 1)", "realised kitchen time is unknown at order time; avg_prep_min used instead"],
    ["rider_load", "kept (same as Stage 1)", "the rider's current queue is known to the dispatcher when the order is placed"],
], columns=["column", "decision", "reason"])))
L("\n## 11. Logistic regression\n")
L(md_table(lr_rows))
L(f"\nHand check from the confusion-matrix cells (default model): precision = TP/(TP+FP) = {tp}/({tp}+{fp}) = {prec_h:.4f}, "
  f"recall = TP/(TP+FN) = {tp}/({tp}+{fn}) = {rec_h:.4f}, F1 = {f1_h:.4f} — asserted equal to scikit-learn.\n")
L("Class predictions vs predicted probabilities (first five test orders): the class is just the probability cut at 0.5, "
  "so a rare-event model almost never says 'cancel' even when the risk is several times the base rate.\n")
L(md_table(five))
L("\nClass weights inversely proportional to class frequency make the model trade precision for recall: far more "
  "cancellations are caught at 0.5, at the price of many more false alarms.\n")
L("## 12. Five approaches — stratified 5-fold CV on training (shuffle=True, random_state=42, identical folds)\n")
L("Approach (c) uses `imblearn.pipeline.Pipeline(features → prep → SMOTE → model)`: the sampler runs only in `fit`, "
  "i.e. only on the training folds; validation folds and the test set are never oversampled.\n")
L(md_table(cv_table))
L(f"\nBest by mean CV PR-AUC: **{best_name}**. The gap to the runner-up is {gap:.4f}, "
  + (f"smaller than one fold standard deviation ({cv_table.pr_auc_fold_std[0]:.4f}) — this is a near-tie and the "
     "ranking could flip with other folds; the stated criterion is still applied." if near_tie else
     f"larger than one fold standard deviation ({cv_table.pr_auc_fold_std[0]:.4f}).") + "\n")
L("## 13. Decision tree and pruning\n")
L(md_table(tree_table))
L(f"\nThe unpruned tree memorises the training set (train PR-AUC near 1) and generalises poorly; pruning shrinks the "
  f"train–test gap from {tree_table.gap[0]:.3f} to {tree_table.gap[1]:.3f}.\n")
L(f"Root Gini impurity by hand: 1 − (p0² + p1²) = 1 − ({props[0]:.6f}² + {props[1]:.6f}²) = **{gini_hand:.10f}**; "
  f"library root impurity = {full_tree.tree_.impurity[0]:.10f} (asserted equal within 1e-9).\n")
L("Pruned tree rules (depth ≤ 4):\n")
L("```\n" + rules + "```\n")
L("## 14. Threshold by business cost\n")
L(f"Out-of-fold probabilities of **{best_name}** on the training set (same stratified folds) were swept from 0.05 to 0.95 "
  f"in steps of 0.01; expected cost = (120·FN + 15·FP) / orders × 1000. Lowest training cost at **threshold = {thr:.2f}** "
  f"(saved to `models/cancel_threshold.json`). Selected rows of the sweep:\n")
L(md_table(sweep[sweep.threshold.isin(np.round([0.05, 0.1, thr - 0.02, thr, thr + 0.02, 0.3, 0.5, 0.7, 0.9], 2))], 4))
L("\nApplied once to the test set (model refit on all training data):\n")
L(md_table(test_cmp.rename(columns={"threshold": "threshold (fixed beforehand)"}), 4))
L(f"\nTest PR-AUC {test_pr_auc:.4f} ({test_pr_auc / noskill_pr:.1f}× the no-skill rate), ROC-AUC {test_roc:.4f}. Because a missed "
  "cancellation costs eight times a confirmation call, the cost-optimal threshold sits far below 0.5: flag liberally.\n")
L("## 15. SHAP explanation (XGBoost, TreeExplainer)\n")
L("Global importance — top five features by mean |SHAP| (log-odds) on the test set:\n")
L(md_table(pd.DataFrame({"feature": glob.index, "mean |SHAP|": glob.values})))
L("\nThree test orders. Additivity asserted: base value + Σ SHAP = raw log-odds margin (`predict(X, output_margin=True)`) within 1e-4.\n")
L(md_table(pd.DataFrame(local_rows, columns=["order", "order_id", "P(cancel)", "base value", "raw margin", "base + ΣSHAP",
                                             "top-3 contributions (log-odds)"]), 4))
L("")
for lab, row, p, top in local_text:
    drivers = ", ".join(f"{k.split('__', 1)[1]} ({'raises' if v > 0 else 'lowers'} risk)" for k, v in top.items())
    L(f"- **{lab}** (order {row.order_id}, {row.payment_mode}, {row.distance_km} km, rider load {row.rider_load}, "
      f"weather {row.weather}, INR {row.order_value_inr:.0f}): predicted risk {p:.1%}; main drivers {drivers}.")
L("\nOperations reading: the highest-risk order combines the risk factors the business already suspects (cash on "
  "delivery, a long trip, a busy rider, bad weather or a big basket) and deserves a confirmation call; the median order "
  "is unremarkable; the lowest-risk order is short, prepaid and promo-backed, so no action is needed.\n")
L("## 16. Artefacts\n")
L(f"- `models/cancel_pipeline.joblib` ({size_kb:.1f} KB; SHA-256 `{sha}`), first step `features` = "
  "`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.\n- `models/cancel_threshold.json` "
  f"(threshold {thr:.2f}).\n- Never load a pickled model from an untrusted source.\n")
open("reports/partB_cancel_risk.md", "w").write("\n".join(md))
print("wrote reports/partB_cancel_risk.md")
