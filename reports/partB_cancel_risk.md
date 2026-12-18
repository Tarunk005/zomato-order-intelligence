# Part B, Stage 2 — Cancellation-risk classifier

All numbers are printed by `scripts/partB_cancel.py`. Costs: missed cancellation (FN) = INR 120 (wasted rider dispatch); false alarm (FP) = INR 15 (proactive confirmation call).

## 9. Framing and imbalance

Positive class = `cancelled == 1` (the order is cancelled before delivery). Predicted at order time.

| set | not cancelled (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8942 | 626 | 0.0654 |
| test | 2235 | 157 | 0.0656 |

- Accuracy of a 'never cancelled' dummy on test: **0.9344**.
- No-skill PR-AUC = positive rate = **0.0656**.

Accuracy is misleading because the dummy already scores ~93% while catching zero cancellations, and ROC-AUC is flattered by the huge pool of easy true negatives (the false-positive rate stays small even when false alarms outnumber real catches). Precision-recall AUC focuses only on how well the positives are ranked and what share of flags are real, which is exactly the operational question for a rare event.

## 10. Leakage audit

A plain logistic regression that includes `refund_issued` and `delivery_time_min` reaches test **ROC-AUC = 0.9981** — suspiciously perfect. `refund_issued` is written after the outcome (every cancelled order is refunded), and `delivery_time_min` only exists once the order has been delivered; neither is known when the order is placed. Both are removed; everything below uses the leak-free feature set of `src/features.py`.

| column | decision | reason |
|---|---|---|
| refund_issued | excluded | recorded after the outcome; = 1 for every cancellation (demonstrated above) |
| delivery_time_min | excluded | the Stage 1 target; observed only after delivery |
| order_id, customer_id | excluded | identifiers |
| cancelled | target | — |
| prep_time_min | excluded (same as Stage 1) | realised kitchen time is unknown at order time; avg_prep_min used instead |
| rider_load | kept (same as Stage 1) | the rider's current queue is known to the dispatcher when the order is placed |

## 11. Logistic regression

| logistic regression @0.5 | TN | FP | FN | TP | precision | recall | F1 |
|---|---|---|---|---|---|---|---|
| default | 2228 | 7 | 142 | 15 | 0.6818 | 0.0955 | 0.1676 |
| class_weight='balanced' | 1660 | 575 | 41 | 116 | 0.1679 | 0.7389 | 0.2736 |

Hand check from the confusion-matrix cells (default model): precision = TP/(TP+FP) = 15/(15+7) = 0.6818, recall = TP/(TP+FN) = 15/(15+142) = 0.0955, F1 = 0.1676 — asserted equal to scikit-learn.

Class predictions vs predicted probabilities (first five test orders): the class is just the probability cut at 0.5, so a rare-event model almost never says 'cancel' even when the risk is several times the base rate.

| order_id | actual | predicted class (0.5) | P(cancel) |
|---|---|---|---|
| 100376 | 0 | 0 | 0.0217 |
| 105045 | 0 | 0 | 0.2273 |
| 105272 | 0 | 0 | 0.0098 |
| 104708 | 0 | 0 | 0.0076 |
| 101619 | 1 | 1 | 0.5384 |

Class weights inversely proportional to class frequency make the model trade precision for recall: far more cancellations are caught at 0.5, at the price of many more false alarms.

## 12. Five approaches — stratified 5-fold CV on training (shuffle=True, random_state=42, identical folds)

Approach (c) uses `imblearn.pipeline.Pipeline(features → prep → SMOTE → model)`: the sampler runs only in `fit`, i.e. only on the training folds; validation folds and the test set are never oversampled.

| approach | precision | recall | f1 | pr_auc | pr_auc_fold_std | roc_auc |
|---|---|---|---|---|---|---|
| (e) XGB scale_pos_weight | 0.1692 | 0.6118 | 0.2648 | 0.2607 | 0.0303 | 0.7713 |
| (a) LR default | 0.5135 | 0.0527 | 0.0949 | 0.2603 | 0.0349 | 0.7789 |
| (d) RF class weights | 0.3669 | 0.1806 | 0.2413 | 0.2515 | 0.0388 | 0.7723 |
| (c) LR + SMOTE (imblearn, train folds only) | 0.1534 | 0.6838 | 0.2506 | 0.2479 | 0.0310 | 0.7737 |
| (b) LR class weights | 0.1505 | 0.6790 | 0.2463 | 0.2471 | 0.0302 | 0.7759 |

Best by mean CV PR-AUC: **(e) XGB scale_pos_weight**. The gap to the runner-up is 0.0004, smaller than one fold standard deviation (0.0303) — this is a near-tie and the ranking could flip with other folds; the stated criterion is still applied.

## 13. Decision tree and pruning

| tree | depth | leaves | train PR-AUC | test PR-AUC | gap |
|---|---|---|---|---|---|
| unpruned (no depth limit) | 21 | 751 | 1.0000 | 0.0845 | 0.9155 |
| pruned (max_depth=4, min_samples_leaf=50) | 4 | 14 | 0.2033 | 0.2071 | -0.0038 |

The unpruned tree memorises the training set (train PR-AUC near 1) and generalises poorly; pruning shrinks the train–test gap from 0.916 to -0.004.

Root Gini impurity by hand: 1 − (p0² + p1²) = 1 − (0.934574² + 0.065426²) = **0.1222916096**; library root impurity = 0.1222916096 (asserted equal within 1e-9).

Pruned tree rules (depth ≤ 4):

```
|--- num__distance_km <= 1.52
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 0.02
|   |   |   |--- num__rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  0.02
|   |   |   |--- num__rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 1.78
|   |   |   |--- num__order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  1.78
|   |   |   |--- class: 0
|--- num__distance_km >  1.52
|   |--- num__rider_load <= 0.36
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  0.36
|   |   |--- num__order_value_inr <= -0.16
|   |   |   |--- num__distance_km <= 2.19
|   |   |   |   |--- class: 0
|   |   |   |--- num__distance_km >  2.19
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  -0.16
|   |   |   |--- num__hour_cos <= -1.08
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour_cos >  -1.08
|   |   |   |   |--- class: 0
```

## 14. Threshold by business cost

Out-of-fold probabilities of **(e) XGB scale_pos_weight** on the training set (same stratified folds) were swept from 0.05 to 0.95 in steps of 0.01; expected cost = (120·FN + 15·FP) / orders × 1000. Lowest training cost at **threshold = 0.60** (saved to `models/cancel_threshold.json`). Selected rows of the sweep:

| threshold | cost_per_1000 | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| 0.0500 | 13380.5393 | 0.9856 | 0.0680 | 479 | 8463 | 9 | 617 |
| 0.1000 | 12160.8487 | 0.9601 | 0.0737 | 1385 | 7557 | 25 | 601 |
| 0.3000 | 7625.4181 | 0.8051 | 0.1148 | 5054 | 3888 | 122 | 504 |
| 0.5000 | 5996.5510 | 0.6118 | 0.1692 | 7061 | 1881 | 243 | 383 |
| 0.5800 | 5737.8763 | 0.5256 | 0.2040 | 7658 | 1284 | 297 | 329 |
| 0.6000 | 5722.1990 | 0.5000 | 0.2145 | 7796 | 1146 | 313 | 313 |
| 0.6200 | 5846.0493 | 0.4617 | 0.2186 | 7909 | 1033 | 337 | 289 |
| 0.7000 | 5990.2801 | 0.3610 | 0.2668 | 8321 | 621 | 400 | 226 |
| 0.9000 | 7449.8328 | 0.0575 | 0.5294 | 8910 | 32 | 590 | 36 |

Applied once to the test set (model refit on all training data):

| threshold (fixed beforehand) | cost_per_1000 | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| 0.6000 | 5311.4548 | 0.5605 | 0.2298 | 1940 | 295 | 69 | 88 |
| 0.5000 | 5769.2308 | 0.6433 | 0.1763 | 1763 | 472 | 56 | 101 |

Test PR-AUC 0.3142 (4.8× the no-skill rate), ROC-AUC 0.7901. Because a missed cancellation costs eight times a confirmation call, the cost-optimal threshold sits far below 0.5: flag liberally.

## 15. SHAP explanation (XGBoost, TreeExplainer)

Global importance — top five features by mean |SHAP| (log-odds) on the test set:

| feature | mean \|SHAP\| |
|---|---|
| num__rider_load | 0.4821 |
| num__distance_km | 0.4630 |
| num__order_value_inr | 0.4446 |
| cat__payment_mode_cod | 0.4210 |
| num__promo_used | 0.2596 |

Three test orders. Additivity asserted: base value + Σ SHAP = raw log-odds margin (`predict(X, output_margin=True)`) within 1e-4.

| order | order_id | P(cancel) | base value | raw margin | base + ΣSHAP | top-3 contributions (log-odds) |
|---|---|---|---|---|---|---|
| highest risk | 107570 | 0.9545 | -0.0001 | 3.0438 | 3.0438 | cat__weather_heavy_rain +0.845; num__distance_km +0.835; cat__payment_mode_cod +0.572 |
| median risk | 109773 | 0.2783 | -0.0001 | -0.9527 | -0.9527 | num__distance_km -0.516; num__rider_load +0.502; num__order_value_inr -0.342 |
| lowest risk | 104266 | 0.0016 | -0.0001 | -6.4071 | -6.4071 | num__avg_prep_min -1.644; num__rider_load -1.346; num__promo_used -1.095 |

- **highest risk** (order 107570, cod, 10.66 km, rider load 3.0, weather heavy_rain, INR 1353): predicted risk 95.5%; main drivers weather_heavy_rain (raises risk), distance_km (raises risk), payment_mode_cod (raises risk).
- **median risk** (order 109773, upi, 3.0 km, rider load 4.0, weather rain, INR 572): predicted risk 27.8%; main drivers distance_km (lowers risk), rider_load (raises risk), order_value_inr (lowers risk).
- **lowest risk** (order 104266, wallet, nan km, rider load 0.0, weather clear, INR 919): predicted risk 0.2%; main drivers avg_prep_min (lowers risk), rider_load (lowers risk), promo_used (lowers risk).

Operations reading: the highest-risk order combines the risk factors the business already suspects (cash on delivery, a long trip, a busy rider, bad weather or a big basket) and deserves a confirmation call; the median order is unremarkable; the lowest-risk order is short, prepaid and promo-backed, so no action is needed.

## 16. Artefacts

- `models/cancel_pipeline.joblib` (64.9 KB; SHA-256 `afaf4ccd861637d775df690efc0b40aad720b353a67d8cf96d75b7acf0f47d51`), first step `features` = `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.
- `models/cancel_threshold.json` (threshold 0.60).
- Never load a pickled model from an untrusted source.
