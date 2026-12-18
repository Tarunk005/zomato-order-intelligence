# Part C — Customer segmentation, anomaly detection and recommendation

All numbers are printed by `scripts/partC_customer_intelligence.py` (seed 42 throughout).

## 1. Segmentation (K-Means on the four standardised behavioural columns, n_init=10)

Dunn index = (minimum distance between two points in different clusters) / (maximum distance between two points in the same cluster), computed from the full pairwise Euclidean distance matrix in standardised space.

| K | WCSS (inertia) | Dunn index | WCSS drop vs K-1 |
|---|---|---|---|
| 2 | 3587.0425 | 0.1740 |  |
| 3 | 900.6426 | 0.3342 | 2686.4000 |
| 4 | 811.7905 | 0.0108 | 88.9000 |
| 5 | 741.7513 | 0.0138 | 70.0000 |
| 6 | 702.1487 | 0.0282 | 39.6000 |
| 7 | 667.2131 | 0.0282 | 34.9000 |

Elbow: WCSS falls steeply from K=2 to K=3 (drop 2686) and only modestly afterwards (next drops 89, 70, ...), so the elbow is at **K = 3**. The Dunn index is also highest at K = 3 (0.3342): beyond it, new clusters split dense groups, shrinking the closest between-cluster gap faster than the cluster diameters. Both columns point to **K = 3**.

## 2. Segment profiles (unscaled means) and actions

| segment | customers | monthly_orders | avg_order_value_inr | promo_share | late_night_share | business name | recommended action |
|---|---|---|---|---|---|---|---|
| 0 | 338 | 5.076 | 647.268 | 0.150 | 0.402 | Late-night premium | Late-night menus and kitchen partners open after 11 pm; pre-position riders near nightlife hubs |
| 1 | 842 | 3.063 | 280.618 | 0.101 | 0.054 | Occasional light users | Low-cost re-engagement push (weekday lunch reminders) to raise order frequency |
| 2 | 620 | 9.008 | 421.314 | 0.451 | 0.097 | Frequent deal-seekers | Move them from coupons to a Gold-style subscription to keep frequency while cutting discount cost |

PCA on the four standardised features:

| component | explained variance ratio | cumulative |
|---|---|---|
| PC1 | 0.5341 | 0.5341 |
| PC2 | 0.4046 | 0.9387 |
| PC3 | 0.0337 | 0.9724 |
| PC4 | 0.0276 | 1.0000 |

Sum of ratios = 1.000000. Components needed to keep 95% of the variance: **3**.

| segment | business name | PC1 | PC2 |
|---|---|---|---|
| 0 | Late-night premium | 1.4340 | 2.2305 |
| 1 | Occasional light users | -1.5106 | 0.0398 |
| 2 | Frequent deal-seekers | 1.2697 | -1.2700 |

Limitation: PCA only finds linear directions of maximum variance, so it can blur segments that differ along non-linear or low-variance directions, and its components mix all four behaviours, which makes them hard to explain to marketers. With only four inputs it also barely compresses — 3 of 4 components are needed for 95%.

## 3. Anomaly detection on the cleaned orders (train + test, missing numerics median-imputed)

11,960 cleaned orders; 120 of the 120 injected anomalies survive cleaning (0 were removed by the impossible-value step), and recall is measured against those present.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score \|z\| > 3 (order_value_inr) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR fences [-584, 2052] (order_value_inr) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation forest (5 features, contamination 0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity of the isolation forest

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| Isolation forest, contamination 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| Isolation forest, contamination 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| Isolation forest, contamination 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

**Deployment (≤120 words).** Deploy the **z-score |z| > 3** rule: in my table it has the highest F1 (1.000) with precision 1.000 and recall 1.000. A z-score rule fails when the data are strongly skewed (the mean and SD are not a good model of 'normal') and when many extreme values inflate the mean and SD so that the outliers mask themselves. Both conditions are present: `order_value_inr` has training skewness 10.58 (Part A) and the 120 giant baskets push the |z|>3 cut-off to INR 9,184. Here the anomalies are so extreme that the z-rule still catches them, but it would miss moderately large baskets.

## 5. Item-based collaborative filtering

- `interactions.csv`: 19,694 ratings, 2,996 of the 3,000 panel users, 80 restaurants. Sparsity = 1 − 19694/(3000×80) = **0.9179** (over the 2,996 users who rated: 0.9178).
- Hold-out: 20% of ratings at random (`train_test_split`, seed 42): 15,755 train / 3,939 test (10 test ratings belong to users with no training rating → global mean).
- Model: user-mean-centred user × restaurant matrix (unrated = 0), item-item cosine similarity between the centred columns; similarities and user means fitted on the 80% training ratings only.
- Neighbour rule: among the restaurants u rated in training with **positive** similarity to i, keep the ≤10 most similar (ties → smaller restaurant_id); prediction = mean_u + Σ sim·(r_uj − mean_u) / Σ|sim|. No positive neighbour → mean_u; no training rating → global training mean.

| predictor | test RMSE |
|---|---|
| global training mean | 1.1751 |
| item-based CF (k ≤ 10) | 1.0055 |

The item-based predictor is lower by 0.170. Even at 91.8% sparsity each user has ~5 training ratings, and the restaurants share taste groups, so centred co-ratings across 3,000 users give stable restaurant-to-restaurant similarities; the global mean ignores both the user's own level and their taste.

Top-5 recommendations after refitting on **all** ratings (already-rated restaurants excluded; ordered by predicted rating rounded to 6 decimals, ties → smaller restaurant_id):

| user | ratings | user mean | top-5 restaurant_id | predicted ratings |
|---|---|---|---|---|
| 1 | 7 | 2.1430 | 71, 58, 56, 46, 6 | 2.469, 2.344, 2.289, 2.282, 2.279 |
| 2 | 6 | 3.0000 | 42, 68, 10, 8, 59 | 4.782, 4.724, 4.699, 4.680, 4.645 |
| 3 | 3 | 2.6670 | 1, 11, 12, 13, 14 | 4.000, 4.000, 4.000, 4.000, 4.000 |

User 3 has only three ratings (restaurant 2 = 2, restaurant 28 = 4, restaurant 39 = 2; mean 2.667). Positive-similarity neighbours of the five listed restaurants among them: 1→[28], 11→[28], 12→[28], 13→[28], 14→[28]. With a single neighbour the formula collapses to that neighbour's own rating (mean + centred rating), so many candidates tie at the same value and the restaurant_id tie-break decides the list — a cold-start symptom that a popularity fallback or more neighbours would soften.
