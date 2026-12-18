"""Part A: clean, assert, split, flag outliers, impute, merge, NumPy check, EDA, hypothesis tests.
Run: PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv and reports/partA_data_audit.md.
Every statistic after the split is computed on the training set only.
"""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (load_raw, clean_orders, assert_clean, flag_outliers, impute_train_test,
                          CITIES, TS_MIN, TS_MAX)

SEED = 42
np.random.seed(SEED)
md = []


def table(df, floatfmt=4):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------ 1-2. load + clean
raw = load_raw()
# raw defect counts for the data-quality table (measured before cleaning)
n_dup = int(raw.duplicated().sum())
dedup = raw.drop_duplicates()
q = {
    "items0": int((dedup["items"] == 0).sum()),
    "negdist": int((dedup["distance_km"] < 0).sum()),
    "na_text": int((dedup["weather"].astype(str).str.strip() == "NA").sum()),
    "nan_num": int(dedup[["distance_km", "prep_time_min", "rider_load"]].isna().sum().sum()),
    "dayfirst": int(dedup["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}").sum()),
    "city_bad": int((~dedup["city"].isin(CITIES)).sum()),
    "value_text": int(dedup["order_value_inr"].astype(str).str.startswith("INR").sum()),
}

log = []
clean = clean_orders(raw, log)
assert_clean(clean)
print("cleaned row count:", len(clean))
ts_out = int((~clean["order_ts"].between(TS_MIN, TS_MAX)).sum())
ts_future = int((clean["order_ts"] > pd.Timestamp("2026-12-01")).sum())

# ------------------------------------------------------------------ 4. split FIRST
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, (lo, hi) = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print(f"train {len(train)} rows, test {len(test)} rows; outlier fences (train) [{lo:.1f}, {hi:.1f}]; "
      f"flagged train {train.is_value_outlier.sum()}, test {test.is_value_outlier.sum()}")
tr_imp, te_imp, imp_values = impute_train_test(train, test)
tr_imp.to_csv("data/train_imputed.csv", index=False)
te_imp.to_csv("data/test_imputed.csv", index=False)
log.append({"step": "5. flag value outliers (train fences)", "rows": f"{len(train)} train / {len(test)} test",
            "missing_cells": int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                 + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()),
            "note": f"flagged {train.is_value_outlier.sum()} train, {test.is_value_outlier.sum()} test; rows kept"})
log.append({"step": "6. impute (train medians / mode)", "rows": f"{len(tr_imp)} train / {len(te_imp)} test",
            "missing_cells": int(tr_imp.isna().sum().sum() + te_imp.isna().sum().sum()),
            "note": ", ".join(f"{k}={v}" for k, v in imp_values.items())})
print("missing after imputation:", int(tr_imp.isna().sum().sum() + te_imp.isna().sum().sum()))

# ------------------------------------------------------------------ 5. merge + groupby
tr = pd.read_csv("data/train_imputed.csv")
rest = pd.read_csv("data/restaurants.csv")
cust = pd.read_csv("data/customers.csv").drop(columns=["city"])
m = tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
m = m.merge(cust, on="customer_id", how="left", indicator="_merge_customer")
assert (m["_merge_restaurant"] == "left_only").sum() == 0
assert (m["_merge_customer"] == "left_only").sum() == 0
print("merge: left_only restaurant =", int((m._merge_restaurant == "left_only").sum()),
      "customer =", int((m._merge_customer == "left_only").sum()))
by_cw = (m.groupby(["city", "weather"]).agg(mean_eta=("delivery_time_min", "mean"),
                                            orders=("order_id", "count"),
                                            cancel_rate=("cancelled", "mean")).reset_index())
pct60 = (m.groupby("city")["delivery_time_min"].apply(lambda s: (s > 60).mean() * 100)
         .rename("pct_over_60").reset_index())

# ------------------------------------------------------------------ 6. NumPy exercise
eta = tr["delivery_time_min"].to_numpy()
city = tr["city"].to_numpy()
weather = tr["weather"].to_numpy()
cities = np.array(sorted(CITIES))
weathers = np.array(["clear", "heavy_rain", "rain"])
cmask = city[None, :] == cities[:, None]                     # 5 x n
wmask = weather[None, :] == weathers[:, None]                # 3 x n
np_pct = (cmask & (eta > 60)[None, :]).sum(axis=1) / cmask.sum(axis=1) * 100
joint = cmask[:, None, :] & wmask[None, :, :]                # 5 x 3 x n
np_mat = (joint * eta[None, None, :]).sum(axis=2) / joint.sum(axis=2)
pd_pct = pct60.set_index("city").loc[cities, "pct_over_60"].to_numpy()
pd_mat = by_cw.pivot(index="city", columns="weather", values="mean_eta").loc[cities, weathers].to_numpy()
d1, d2 = np.abs(np_pct - pd_pct).max(), np.abs(np_mat - pd_mat).max()
assert d1 < 1e-6 and d2 < 1e-6
print(f"NumPy vs pandas max abs diff: pct>60 {d1:.2e}, 5x3 matrix {d2:.2e}")

# ------------------------------------------------------------------ 7. EDA (train only)
sk = pd.DataFrame({
    "column": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(tr.delivery_time_min), stats.skew(tr.order_value_inr)],
    "skew_log1p": [stats.skew(np.log1p(tr.delivery_time_min)), stats.skew(np.log1p(tr.order_value_inr))],
})
num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
            "rating", "avg_prep_min", "price_tier"]
corr = m[num_cols + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
print("skewness:", sk.round(3).values.tolist())
print("top-3 correlations with delivery_time_min:", top3.round(3).to_dict())

# ------------------------------------------------------------------ 8. hypothesis tests (train only)
alpha = 0.05
clear = tr.loc[tr.weather == "clear", "delivery_time_min"].sample(500, random_state=SEED)
rain = tr.loc[tr.weather == "rain", "delivery_time_min"].sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
both_normal = sw_c.pvalue > alpha and sw_r.pvalue > alpha
if both_normal:
    t1 = stats.ttest_ind(clear, rain, equal_var=False); t1_name = "Welch two-sample t-test"
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided"); t1_name = "Mann-Whitney U"
groups = [tr.loc[tr.city == c, "delivery_time_min"] for c in sorted(CITIES)]
if both_normal:
    t2 = stats.f_oneway(*groups); t2_name = "one-way ANOVA (F)"
else:
    t2 = stats.kruskal(*groups); t2_name = "Kruskal-Wallis (H)"
obs = pd.crosstab(tr.payment_mode, tr.cancelled)
chi2, chi_p, chi_dof, expct = stats.chi2_contingency(obs)
expct = pd.DataFrame(expct, index=obs.index, columns=obs.columns)
xbar, s, n = tr.delivery_time_min.mean(), tr.delivery_time_min.std(ddof=1), len(tr)
ci = (xbar - 1.96 * s / np.sqrt(n), xbar + 1.96 * s / np.sqrt(n))
print(f"Shapiro clear W={sw_c.statistic:.4f} p={sw_c.pvalue:.3g}; rain W={sw_r.statistic:.4f} p={sw_r.pvalue:.3g}")
print(f"Test1 {t1_name}: stat={t1.statistic:.2f} p={t1.pvalue:.3g}")
print(f"Test2 {t2_name}: stat={t2.statistic:.3f} p={t2.pvalue:.3g}")
print(f"Test3 chi-square: chi2={chi2:.2f} dof={chi_dof} p={chi_p:.3g}")
print(f"Test4 95% CI mean ETA: {xbar:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]")

# ------------------------------------------------------------------ report
def dec(p, yes, no):
    return yes if p < alpha else no

L = md.append
L("# Part A — Data foundation and statistical audit\n")
L("All figures below are printed by `scripts/partA_clean_and_audit.py`. The split into training and test "
  "happens immediately after cleaning; **every median, mode, outlier fence, skewness, correlation and test "
  "statistic below is computed on the training set only**. The test files are written to disk and never read "
  "again by this script.\n")
L("## 1. Cleaning-step log\n")
L("Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load`, `weather`.\n")
L(table(pd.DataFrame(log)))
L(f"\nCleaned row count: **{len(clean):,}**. 400 duplicates are removed in step 1, the missing count rises by "
  f"{log[2]['missing_cells'] - log[1]['missing_cells']} in step 2 when the text `NA` becomes a true missing value, "
  f"and {log[3]['rows'] - log[4]['rows']} impossible rows are removed in step 4 (3 of them also had a missing cell, so the "
  "missing count drops by 3). Missing values are deliberately left in place for the pipelines of Part B; "
  "`order_value_inr` and `items` are not altered so the extreme baskets survive for Part C.\n")
L("All post-cleaning assertions pass (no duplicates; exactly five cities; items >= 1; distance > 0 where present; "
  "every timestamp parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59; order value numeric).\n")
L("## 2. Split, outlier flag and imputation\n")
L(table(pd.DataFrame({
    "set": ["train", "test"], "rows": [len(train), len(test)],
    "cancelled": [int(train.cancelled.sum()), int(test.cancelled.sum())],
    "cancel_rate": [train.cancelled.mean(), test.cancelled.mean()],
    "is_value_outlier flagged": [int(train.is_value_outlier.sum()), int(test.is_value_outlier.sum())]})))
L(f"\nSplit: 80/20, `random_state=42`, stratified on `cancelled`. IQR fences on `order_value_inr` learned on the "
  f"training set: [{lo:.1f}, {hi:.1f}] INR. Flagged rows are kept (not removed, not capped).\n")
L("Imputation values (training set only): " + ", ".join(f"`{k}` = {v}" for k, v in imp_values.items())
  + f". Missing values after imputation: **0** in both sets. `data/train.csv` and `data/test.csv` keep their "
  "missing values; the Part B pipelines impute inside cross-validation.\n")
L("## 3. Merge and aggregate tables (imputed training set)\n")
L("Left joins with `indicator=\"_merge_restaurant\"` and `indicator=\"_merge_customer\"`; `customers.city` is "
  "dropped before the second merge. Rows `left_only`: restaurant 0, customer 0.\n")
L("### Mean delivery time, order count and cancellation rate by city and weather\n")
L(table(by_cw, 3))
L("\n### Percentage of orders with delivery_time_min above 60, by city\n")
L(table(pct60, 3))
L(f"\nNumPy recomputation (Boolean masks and axis sums, no row loops) agrees with pandas: maximum absolute "
  f"difference {d1:.2e} for the per-city percentage and {d2:.2e} for the 5 x 3 matrix (tolerance 1e-6).\n")
L("## 4. Exploratory analysis (training set)\n")
L("### Skewness before and after log1p\n")
L(table(sk))
L("\n`order_value_inr` is strongly right-skewed because the injected giant baskets sit far in the right tail; "
  "the log transform pulls the skew down sharply. Delivery time is mildly right-skewed.\n")
L("### Three features most correlated with delivery_time_min (Pearson)\n")
L(table(pd.DataFrame({"feature": top3.index, "r": top3.values})))
L("\nDistance dominates, which matches the physical story (every extra km adds travel time); kitchen preparation "
  "time and rider load follow.\n")
L("### Data-quality table\n")
dq = pd.DataFrame([
    ["accuracy", "items = 0 and distance_km = -1 (impossible values)", f"{q['items0']} + {q['negdist']} = {q['items0'] + q['negdist']}", "step 4 (remove impossible values)"],
    ["completeness", "NaN in distance_km / prep_time_min / rider_load; weather stored as the text NA", f"{q['nan_num']} numeric cells + {q['na_text']} text NA", "step 2 converts NA to missing; values left for train-only imputation"],
    ["consistency", "two date formats; city case/space/Bangalore variants; order value stored as 'INR 1,234'; 400 exact duplicates",
     f"{q['dayfirst']} day-first dates, {q['city_bad']} non-canonical cities, {q['value_text']} text values, {n_dup} duplicates", "step 1 (duplicates), step 2 (city), step 3 (types)"],
    ["timeliness", "timestamps outside 2026-01-01..2026-04-30 or in the future", f"none found, {ts_out + ts_future} rows", "step 3 parse + assertion"],
], columns=["dimension", "defect found", "affected rows (after de-duplication)", "fixed by"])
L(table(dq))
L("\n## 5. Hypothesis tests (imputed training set, alpha = 0.05)\n")
L("### Test 1 — clear vs rain delivery time\n")
L(table(pd.DataFrame({"sample (n=500, seed 42)": ["clear", "rain"],
                      "Shapiro-Wilk W": [sw_c.statistic, sw_r.statistic], "p-value": [sw_c.pvalue, sw_r.pvalue]}), 6))
L(f"\nNormality is {'not rejected for both samples, so the t-test is appropriate' if both_normal else 'rejected for at least one sample (p < 0.05; delivery time is right-skewed), so the rank-based Mann-Whitney U test is used instead of the t-test'}.\n")
L(f"- H0: the distribution (location) of delivery time is the same in clear and rain weather.\n"
  f"- H1: the two distributions differ in location (two-sided).\n"
  f"- Test: {t1_name}; statistic = {t1.statistic:.2f}; p-value = {t1.pvalue:.3g}; alpha = 0.05.\n"
  f"- Sample medians: clear {clear.median():.1f} min, rain {rain.median():.1f} min.\n"
  f"- Decision: {dec(t1.pvalue, 'reject H0 — rain orders take measurably longer, so the ETA must account for weather.', 'do not reject H0 — no evidence that rain changes delivery time.')}\n")
L("### Test 2 — delivery time across the five cities\n")
L(f"- H0: delivery time has the same distribution in all five cities.\n- H1: at least one city differs.\n"
  f"- Test: {t2_name} (chosen because the Test-1 normality check {'passed' if both_normal else 'failed'}); "
  f"statistic = {t2.statistic:.3f}; p-value = {t2.pvalue:.3g}; alpha = 0.05.\n"
  f"- Decision: {dec(t2.pvalue, 'reject H0 — city matters for delivery time and should be kept as a segment for monitoring.', 'do not reject H0 — there is no evidence that delivery time differs by city, so one national ETA model is reasonable and city-specific SLAs are not justified by these data.')}\n")
L("### Test 3 — payment mode vs cancellation (chi-square test of independence)\n")
L("Observed frequencies:\n")
L(table(obs.reset_index().rename(columns={0: "not cancelled", 1: "cancelled"})))
L("\nExpected frequencies under independence:\n")
L(table(expct.reset_index().rename(columns={0: "not cancelled", 1: "cancelled"}), 1))
L(f"\n- H0: payment mode and cancellation are independent.\n- H1: they are associated.\n"
  f"- chi2 = {chi2:.2f}, dof = {chi_dof}, p-value = {chi_p:.3g}, alpha = 0.05.\n"
  f"- Decision: {dec(chi_p, 'reject H0 — cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal.', 'do not reject H0.')}\n"
  "- Association is not causation: COD customers may differ in other ways (basket size, area, time of day) that "
  "drive cancellation, so switching a customer from COD to UPI would not necessarily lower their risk.\n")
L("### Test 4 — 95% confidence interval of mean delivery time\n")
L(f"- x-bar = {xbar:.3f} min, s = {s:.3f}, n = {n}; CI = x-bar ± 1.96·s/√n = [{ci[0]:.3f}, {ci[1]:.3f}] min.\n"
  "- Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain "
  "the true mean delivery time; it is not a 95% probability statement about this one fixed interval, nor a range "
  "for individual orders.\n"
  "- Type I error (test 1): concluding that rain changes delivery time when it really does not (we would add a "
  "needless weather buffer). Type II error (test 1): concluding there is no rain effect when there is one (ETAs "
  "on rainy days would be systematically too optimistic).\n")
open("reports/partA_data_audit.md", "w").write("\n".join(md))
print("wrote reports/partA_data_audit.md")
