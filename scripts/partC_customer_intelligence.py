"""Part C: customer segmentation, PCA, anomaly detection, item-based recommender.
Run: PYTHONPATH=. python scripts/partC_customer_intelligence.py
"""
import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import cdist, pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.recommender import ItemCF
from src.reporting import md_table, rmse

SEED = 42
np.random.seed(SEED)
md = []
L = md.append

# ------------------------------------------------------------- 1. segmentation
cust = pd.read_csv("data/customers.csv")
FEATS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
Z = StandardScaler().fit_transform(cust[FEATS])
D = squareform(pdist(Z))


def dunn(labels):
    same = labels[:, None] == labels[None, :]
    min_between = D[~same].min()
    max_within = D[same].max()
    return min_between / max_within


krows, fits = [], {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Z)
    fits[k] = km
    krows.append({"K": k, "WCSS (inertia)": km.inertia_, "Dunn index": dunn(km.labels_)})
ktab = pd.DataFrame(krows)
ktab["WCSS drop vs K-1"] = (-ktab["WCSS (inertia)"].diff()).round(1)
print(ktab.round(4).to_string(index=False))
K = int(ktab.loc[ktab["Dunn index"].idxmax(), "K"])
drops = ktab["WCSS (inertia)"].diff().abs().values
print(f"chosen K = {K}")
km = fits[K]
cust["segment"] = km.labels_
prof = cust.groupby("segment")[FEATS].mean()
prof.insert(0, "customers", cust.segment.value_counts().sort_index())


def name_segment(r):
    if r.late_night_share > 0.25:
        return ("Late-night premium", "Late-night menus and kitchen partners open after 11 pm; pre-position riders near nightlife hubs")
    if r.promo_share > 0.3:
        return ("Frequent deal-seekers", "Move them from coupons to a Gold-style subscription to keep frequency while cutting discount cost")
    return ("Occasional light users", "Low-cost re-engagement push (weekday lunch reminders) to raise order frequency")


names = prof.apply(name_segment, axis=1)
prof["business name"] = [n[0] for n in names]
prof["recommended action"] = [n[1] for n in names]

pca = PCA(random_state=SEED).fit(Z)
evr = pca.explained_variance_ratio_
assert abs(evr.sum() - 1) < 1e-6
n95 = int(np.searchsorted(np.cumsum(evr), 0.95) + 1)
cent2d = pca.transform(km.cluster_centers_)[:, :2]
print("PCA explained variance ratio:", evr.round(4), "components for 95%:", n95)

# ------------------------------------------------------------- 3. anomaly detection
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
truth = set(pd.read_csv("data/anomaly_truth.csv").order_id)
truth_present = truth & set(orders.order_id)
AF = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
X = orders[AF].fillna(orders[AF].median())
is_true = orders.order_id.isin(truth).values
print(f"cleaned orders {len(orders)}; injected anomalies present after cleaning {len(truth_present)} of {len(truth)}")


def score(name, flags):
    flags = np.asarray(flags, bool)
    tp = int((flags & is_true).sum()); n = int(flags.sum())
    p = tp / n if n else 0.0; r = tp / is_true.sum()
    return {"method": name, "flagged": n, "true positives": tp, "precision": p, "recall": r,
            "F1": 2 * p * r / (p + r) if p + r else 0.0}


v = X.order_value_inr
z = (v - v.mean()) / v.std()
q1, q3 = v.quantile([0.25, 0.75]); iqr = q3 - q1
iso = IsolationForest(contamination=0.01, random_state=SEED).fit(X)
anom = pd.DataFrame([score("z-score |z| > 3 (order_value_inr)", z.abs() > 3),
                     score(f"IQR fences [{q1 - 1.5 * iqr:.0f}, {q3 + 1.5 * iqr:.0f}] (order_value_inr)",
                           ~v.between(q1 - 1.5 * iqr, q3 + 1.5 * iqr)),
                     score("Isolation forest (5 features, contamination 0.01)", iso.predict(X) == -1)])
print(anom.round(4).to_string(index=False))
cont = pd.DataFrame([score(f"Isolation forest, contamination {c}", IsolationForest(contamination=c, random_state=SEED).fit(X).predict(X) == -1)
                     for c in (0.005, 0.01, 0.02)])
print(cont.round(4).to_string(index=False))
skew_val = stats.skew(pd.read_csv("data/train_imputed.csv").order_value_inr)
skew_clean = stats.skew(v[~is_true])
z_thresh_value = v.mean() + 3 * v.std()

# ------------------------------------------------------------- 5. item-based CF
inter = pd.read_csv("data/interactions.csv")
U_panel, I = 3000, 80
spars_panel = 1 - len(inter) / (U_panel * I)
spars_obs = 1 - len(inter) / (inter.user_id.nunique() * I)
tr_r, te_r = train_test_split(inter, test_size=0.2, random_state=SEED)
cf = ItemCF(I).fit(tr_r)
gm = tr_r.rating.mean()
rmse_global = rmse(te_r.rating, np.full(len(te_r), gm))
preds = np.array([cf.predict(int(u), int(i)) for u, i in zip(te_r.user_id, te_r.restaurant_id)])
rmse_item = rmse(te_r.rating, preds)
n_cold = int((~te_r.user_id.isin(cf.user_mean)).sum())
print(f"sparsity {spars_panel:.4f}; test RMSE global-mean {rmse_global:.4f}, item-based {rmse_item:.4f}")
assert rmse_item < rmse_global
cf_all = ItemCF(I).fit(inter)
tops = {}
for u in (1, 2, 3):
    tops[u] = cf_all.top_n(u, 5)
    print(f"user {u} ({len(cf_all.rated[u])} ratings, mean {cf_all.user_mean[u]:.3f}): {[i for _, i in tops[u]]}")
    assert not set(i for _, i in tops[u]) & set(cf_all.rated[u])

# ------------------------------------------------------------- report
L("# Part C — Customer segmentation, anomaly detection and recommendation\n")
L("All numbers are printed by `scripts/partC_customer_intelligence.py` (seed 42 throughout).\n")
L("## 1. Segmentation (K-Means on the four standardised behavioural columns, n_init=10)\n")
L("Dunn index = (minimum distance between two points in different clusters) / (maximum distance between two points "
  "in the same cluster), computed from the full pairwise Euclidean distance matrix in standardised space.\n")
L(md_table(ktab, 4))
L(f"\nElbow: WCSS falls steeply from K=2 to K=3 (drop {drops[1]:.0f}) and only modestly afterwards "
  f"(next drops {drops[2]:.0f}, {drops[3]:.0f}, ...), so the elbow is at **K = 3**. The Dunn index is also highest at "
  f"K = {K} ({ktab['Dunn index'].max():.4f}): beyond it, new clusters split dense groups, shrinking the closest "
  f"between-cluster gap faster than the cluster diameters. Both columns point to **K = {K}**.\n")
L("## 2. Segment profiles (unscaled means) and actions\n")
L(md_table(prof.reset_index(), 3))
L("\nPCA on the four standardised features:\n")
L(md_table(pd.DataFrame({"component": [f"PC{i + 1}" for i in range(4)], "explained variance ratio": evr,
                         "cumulative": np.cumsum(evr)}), 4))
L(f"\nSum of ratios = {evr.sum():.6f}. Components needed to keep 95% of the variance: **{n95}**.\n")
L(md_table(pd.DataFrame({"segment": range(K), "business name": prof["business name"].values,
                         "PC1": cent2d[:, 0], "PC2": cent2d[:, 1]}), 4))
L("\nLimitation: PCA only finds linear directions of maximum variance, so it can blur segments that differ along "
  "non-linear or low-variance directions, and its components mix all four behaviours, which makes them hard to "
  f"explain to marketers. With only four inputs it also barely compresses — {n95} of 4 components are needed for 95%.\n")
L("## 3. Anomaly detection on the cleaned orders (train + test, missing numerics median-imputed)\n")
L(f"{len(orders):,} cleaned orders; {len(truth_present)} of the 120 injected anomalies survive cleaning "
  f"({len(truth) - len(truth_present)} were removed by the impossible-value step), and recall is measured against "
  "those present.\n")
L(md_table(anom, 4))
L("\n## 4. Sensitivity of the isolation forest\n")
L(md_table(cont, 4))
best_row = pd.concat([anom, cont]).sort_values("F1", ascending=False).iloc[0]
L(f"\n**Deployment (≤120 words).** Deploy the **{best_row.method.split(' (')[0].split(',')[0]}** rule: in my table it has "
  f"the highest F1 ({best_row.F1:.3f}) with precision {best_row.precision:.3f} and recall {best_row.recall:.3f}. "
  "A z-score rule fails when the data are strongly skewed (the mean and SD are not a good model of 'normal') and when "
  "many extreme values inflate the mean and SD so that the outliers mask themselves. Both conditions are present: "
  f"`order_value_inr` has training skewness {skew_val:.2f} (Part A) and the 120 giant baskets push the |z|>3 cut-off to "
  f"INR {z_thresh_value:,.0f}. Here the anomalies are so extreme that the z-rule still catches them, but it would miss "
  "moderately large baskets.\n")
L("## 5. Item-based collaborative filtering\n")
L(f"- `interactions.csv`: {len(inter):,} ratings, {inter.user_id.nunique():,} of the 3,000 panel users, 80 restaurants. "
  f"Sparsity = 1 − {len(inter)}/(3000×80) = **{spars_panel:.4f}** (over the 2,996 users who rated: {spars_obs:.4f}).\n"
  f"- Hold-out: 20% of ratings at random (`train_test_split`, seed 42): {len(tr_r):,} train / {len(te_r):,} test "
  f"({n_cold} test ratings belong to users with no training rating → global mean).\n"
  "- Model: user-mean-centred user × restaurant matrix (unrated = 0), item-item cosine similarity between the centred "
  "columns; similarities and user means fitted on the 80% training ratings only.\n"
  "- Neighbour rule: among the restaurants u rated in training with **positive** similarity to i, keep the ≤10 most "
  "similar (ties → smaller restaurant_id); prediction = mean_u + Σ sim·(r_uj − mean_u) / Σ|sim|. No positive "
  "neighbour → mean_u; no training rating → global training mean.\n")
L(md_table(pd.DataFrame({"predictor": ["global training mean", "item-based CF (k ≤ 10)"],
                         "test RMSE": [rmse_global, rmse_item]}), 4))
L(f"\nThe item-based predictor is lower by {rmse_global - rmse_item:.3f}. Even at {spars_panel:.1%} sparsity each user "
  "has ~5 training ratings, and the restaurants share taste groups, so centred co-ratings across 3,000 users give "
  "stable restaurant-to-restaurant similarities; the global mean ignores both the user's own level and their taste.\n")
L("Top-5 recommendations after refitting on **all** ratings (already-rated restaurants excluded; ordered by predicted "
  "rating rounded to 6 decimals, ties → smaller restaurant_id):\n")
rows = []
for u, lst in tops.items():
    rows.append([u, len(cf_all.rated[u]), round(cf_all.user_mean[u], 3),
                 ", ".join(str(i) for _, i in lst), ", ".join(f"{p:.3f}" for p, _ in lst)])
L(md_table(pd.DataFrame(rows, columns=["user", "ratings", "user mean", "top-5 restaurant_id", "predicted ratings"])))
u3 = cf_all.rated[3]
nb3 = {i: [j for j in u3 if cf_all.sim[i - 1, j - 1] > 0] for _, i in tops[3]}
L(f"\nUser 3 has only three ratings ({', '.join(f'restaurant {j} = {r:.0f}' for j, r in u3.items())}; mean "
  f"{cf_all.user_mean[3]:.3f}). Positive-similarity neighbours of the five listed restaurants among them: "
  f"{', '.join(f'{i}→{nb3[i]}' for i in nb3)}. With a single neighbour the formula collapses to that neighbour's own "
  "rating (mean + centred rating), so many candidates tie at the same value and the restaurant_id tie-break decides "
  "the list — a cold-start symptom that a popularity fallback or more neighbours would soften.\n")
open("reports/partC_customer_intelligence.md", "w").write("\n".join(md))
print("wrote reports/partC_customer_intelligence.md")
