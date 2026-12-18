# Part A — Data foundation and statistical audit

All figures below are printed by `scripts/partA_clean_and_audit.py`. The split into training and test happens immediately after cleaning; **every median, mode, outlier fence, skewness, correlation and test statistic below is computed on the training set only**. The test files are written to disk and never read again by this script.

## 1. Cleaning-step log

Missing cells = total missing values across `distance_km`, `prep_time_min`, `rider_load`, `weather`.

| step | rows | missing_cells | note |
|---|---|---|---|
| raw | 12400 | 1245 | loaded with keep_default_na=False, na_values=[''] |
| 1. remove exact duplicates | 12000 | 1200 | drop_duplicates(keep='first') |
| 2. standardise strings | 12000 | 1440 | strip, title-case city, Bangalore->Bengaluru, weather 'NA'->missing |
| 3. correct types | 12000 | 1440 | order_value_inr -> float; order_ts parsed with two explicit formats |
| 4. remove impossible values | 11960 | 1437 | items == 0 or distance_km < 0 |
| 5. flag value outliers (train fences) | 9568 train / 2392 test | 1437 | flagged 124 train, 30 test; rows kept |
| 6. impute (train medians / mode) | 9568 train / 2392 test | 0 | distance_km=3.56, prep_time_min=18.2, rider_load=2.0, weather=clear |

Cleaned row count: **11,960**. 400 duplicates are removed in step 1, the missing count rises by 240 in step 2 when the text `NA` becomes a true missing value, and 40 impossible rows are removed in step 4 (3 of them also had a missing cell, so the missing count drops by 3). Missing values are deliberately left in place for the pipelines of Part B; `order_value_inr` and `items` are not altered so the extreme baskets survive for Part C.

All post-cleaning assertions pass (no duplicates; exactly five cities; items >= 1; distance > 0 where present; every timestamp parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59; order value numeric).

## 2. Split, outlier flag and imputation

| set | rows | cancelled | cancel_rate | is_value_outlier flagged |
|---|---|---|---|---|
| train | 9568 | 626 | 0.0654 | 124 |
| test | 2392 | 157 | 0.0656 | 30 |

Split: 80/20, `random_state=42`, stratified on `cancelled`. IQR fences on `order_value_inr` learned on the training set: [-589.0, 2059.0] INR. Flagged rows are kept (not removed, not capped).

Imputation values (training set only): `distance_km` = 3.56, `prep_time_min` = 18.2, `rider_load` = 2.0, `weather` = clear. Missing values after imputation: **0** in both sets. `data/train.csv` and `data/test.csv` keep their missing values; the Part B pipelines impute inside cross-validation.

## 3. Merge and aggregate tables (imputed training set)

Left joins with `indicator="_merge_restaurant"` and `indicator="_merge_customer"`; `customers.city` is dropped before the second merge. Rows `left_only`: restaurant 0, customer 0.

### Mean delivery time, order count and cancellation rate by city and weather

| city | weather | mean_eta | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.650 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.150 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.160 |
| Pune | rain | 57.215 | 428 | 0.056 |

### Percentage of orders with delivery_time_min above 60, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.285 |
| Delhi | 30.720 |
| Hyderabad | 29.198 |
| Mumbai | 30.109 |
| Pune | 30.020 |

NumPy recomputation (Boolean masks and axis sums, no row loops) agrees with pandas: maximum absolute difference 0.00e+00 for the per-city percentage and 1.42e-14 for the 5 x 3 matrix (tolerance 1e-6).

## 4. Exploratory analysis (training set)

### Skewness before and after log1p

| column | skew_raw | skew_log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

`order_value_inr` is strongly right-skewed because the injected giant baskets sit far in the right tail; the log transform pulls the skew down sharply. Delivery time is mildly right-skewed.

### Three features most correlated with delivery_time_min (Pearson)

| feature | r |
|---|---|
| distance_km | 0.7820 |
| prep_time_min | 0.3703 |
| avg_prep_min | 0.3310 |

Distance dominates, which matches the physical story (every extra km adds travel time); kitchen preparation time and rider load follow.

### Data-quality table

| dimension | defect found | affected rows (after de-duplication) | fixed by |
|---|---|---|---|
| accuracy | items = 0 and distance_km = -1 (impossible values) | 25 + 15 = 40 | step 4 (remove impossible values) |
| completeness | NaN in distance_km / prep_time_min / rider_load; weather stored as the text NA | 1200 numeric cells + 240 text NA | step 2 converts NA to missing; values left for train-only imputation |
| consistency | two date formats; city case/space/Bangalore variants; order value stored as 'INR 1,234'; 400 exact duplicates | 2400 day-first dates, 1438 non-canonical cities, 1200 text values, 400 duplicates | step 1 (duplicates), step 2 (city), step 3 (types) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or in the future | none found, 0 rows | step 3 parse + assertion |

## 5. Hypothesis tests (imputed training set, alpha = 0.05)

### Test 1 — clear vs rain delivery time

| sample (n=500, seed 42) | Shapiro-Wilk W | p-value |
|---|---|---|
| clear | 0.965823 | 0.000000 |
| rain | 0.982344 | 0.000009 |

Normality is rejected for at least one sample (p < 0.05; delivery time is right-skewed), so the rank-based Mann-Whitney U test is used instead of the t-test.

- H0: the distribution (location) of delivery time is the same in clear and rain weather.
- H1: the two distributions differ in location (two-sided).
- Test: Mann-Whitney U; statistic = 89128.50; p-value = 4e-15; alpha = 0.05.
- Sample medians: clear 48.5 min, rain 56.8 min.
- Decision: reject H0 — rain orders take measurably longer, so the ETA must account for weather.

### Test 2 — delivery time across the five cities

- H0: delivery time has the same distribution in all five cities.
- H1: at least one city differs.
- Test: Kruskal-Wallis (H) (chosen because the Test-1 normality check failed); statistic = 2.994; p-value = 0.559; alpha = 0.05.
- Decision: do not reject H0 — there is no evidence that delivery time differs by city, so one national ETA model is reasonable and city-specific SLAs are not justified by these data.

### Test 3 — payment mode vs cancellation (chi-square test of independence)

Observed frequencies:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

- H0: payment mode and cancellation are independent.
- H1: they are associated.
- chi2 = 182.22, dof = 3, p-value = 2.92e-39, alpha = 0.05.
- Decision: reject H0 — cancellation rates differ by payment mode (cash on delivery stands out), so payment mode is a useful risk signal.
- Association is not causation: COD customers may differ in other ways (basket size, area, time of day) that drive cancellation, so switching a customer from COD to UPI would not necessarily lower their risk.

### Test 4 — 95% confidence interval of mean delivery time

- x-bar = 53.917 min, s = 14.557, n = 9568; CI = x-bar ± 1.96·s/√n = [53.625, 54.208] min.
- Interpretation: if we repeated this sampling many times, about 95% of intervals built this way would contain the true mean delivery time; it is not a 95% probability statement about this one fixed interval, nor a range for individual orders.
- Type I error (test 1): concluding that rain changes delivery time when it really does not (we would add a needless weather buffer). Type II error (test 1): concluding there is no rain effect when there is one (ETAs on rainy days would be systematically too optimistic).
