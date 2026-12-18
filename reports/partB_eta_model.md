# Part B, Stage 1 — Delivery-time (ETA) regression

All numbers are printed by `scripts/partB_eta.py`.

## 1. Problem framing

Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of `delivery_time_min` (minutes from order to doorstep) from information available when the estimate is shown. Success metric: **RMSE in minutes** on the held-out test set (MAE and R² as secondary). Baseline: predict the training-set mean (53.92 min) for every order.

- Baseline test RMSE (reporting figure, not used for any choice): **14.750 min**.
- Success criterion: final test RMSE at least 30% below baseline, i.e. **≤ 10.325 min**.
- Result (FINAL row of `experiments/experiment_log.csv`): **5.560 min**, a 62.3% reduction → the criterion is **met**.

## 2. Features and leakage register

`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (cuisine, rating, avg_prep_min, price_tier), extracts the hour and a peak flag (19–21 inclusive), encodes hour as sine/cosine, frequency-encodes `restaurant_id` from a dictionary of training-set order counts (absent id → 0), and adds the interaction `dist_x_rain = distance_km × 1[rain or heavy_rain]` and the binned `distance_band` (short < 3 km, medium 3–7, long ≥ 7, missing). It is the first step of every pipeline as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. The counts are computed once on the whole training set; they use no target, so this leaks nothing about `delivery_time_min` or `cancelled`. After it, a `ColumnTransformer` imputes (median / constant 'missing'), scales numerics and one-hot encodes categoricals (`handle_unknown='ignore'`; `drop='first'` for the linear family, full one-hot for trees) — all fitted on training folds only.

Rank check of the linear-family design matrix on the training set (with an intercept column): **rank = 32**, columns + 1 = **32** → full column rank.

| column | decision | reason |
|---|---|---|
| order_id | excluded | row identifier; carries no causal signal, would let a model memorise rows |
| customer_id | excluded | identifier (privacy) and high-cardinality; customer behaviour is not needed for travel time |
| restaurant_id | transformed | used only through the training-frequency encoding and the restaurants.csv join |
| order_ts | transformed | used only through hour sin/cos and the peak flag |
| delivery_time_min | excluded (target) | the quantity being predicted |
| cancelled | excluded | outcome recorded after the order; unknown when the ETA is shown |
| refund_issued | excluded | recorded after the outcome (equals 1 for every cancellation) — pure leakage |
| is_value_outlier | excluded | Part A audit flag, not a business input |
| prep_time_min | **excluded** | this is the realised kitchen time, measured when the food is handed over — after the estimate is shown. The restaurant's historical `avg_prep_min` (known in advance) is used instead |
| rider_load | **kept** | the dispatcher knows how many orders the candidate rider already holds at the moment the order is placed and the ETA is computed |

The serving schema in Part E follows this register (no `prep_time_min` in the request).

## 3. Linear and distance-based models

5-fold `KFold(shuffle=True, random_state=42)` on the training set. Mean CV RMSE per k (exhaustive grid):

| k | mean_cv_rmse | std_cv_rmse |
|---|---|---|
| 3 | 8.074 | 0.145 |
| 5 | 7.627 | 0.212 |
| 7 | 7.452 | 0.241 |
| 9 | 7.365 | 0.238 |
| 11 | 7.319 | 0.239 |
| 13 | 7.309 | 0.249 |
| 15 | 7.304 | 0.250 |
| 17 | 7.311 | 0.232 |
| 19 | 7.325 | 0.227 |
| 21 | 7.340 | 0.221 |
| 23 | 7.352 | 0.230 |
| 25 | 7.361 | 0.227 |
| 27 | 7.370 | 0.228 |
| 29 | 7.382 | 0.227 |
| 31 | 7.392 | 0.221 |

Chosen k = **15** (lowest mean CV RMSE). Small k overfits noise; large k over-smooths across very different distances.

Linear regression — three largest coefficients (numeric features are standardised, so a coefficient is minutes per one training standard deviation):

| feature | coef (min) | meaning |
|---|---|---|
| cat__weather_heavy_rain | 13.989 | vs the baseline category **weather = clear**, this dummy shifts the ETA by +13.99 min (a difference, not an absolute effect) |
| num__distance_km | 11.119 | +1 SD (2.71 units) of distance_km changes the ETA by +11.12 min (+4.10 min per unit) |
| cat__weather_rain | 5.915 | vs the baseline category **weather = clear**, this dummy shifts the ETA by +5.91 min (a difference, not an absolute effect) |

## 4. Regularisation

Penalty strength chosen by 5-fold GridSearchCV over logarithmic grids (Ridge 10 values 1e-3..1e3; Lasso 10 values 1e-4..1e2; ElasticNet the same 10 alphas × l1_ratio {0.2, 0.5, 0.8}). Mean CV RMSE per grid point:

| model | alpha | mean_cv_rmse | l1_ratio |
|---|---|---|---|
| ElasticNet | 0.0001 | 5.3945 | 0.2000 |
| ElasticNet | 0.0001 | 5.3945 | 0.5000 |
| ElasticNet | 0.0001 | 5.3945 | 0.8000 |
| ElasticNet | 0.0005 | 5.3945 | 0.2000 |
| ElasticNet | 0.0005 | 5.3944 | 0.5000 |
| ElasticNet | 0.0005 | 5.3943 | 0.8000 |
| ElasticNet | 0.0022 | 5.3960 | 0.2000 |
| ElasticNet | 0.0022 | 5.3947 | 0.5000 |
| ElasticNet | 0.0022 | 5.3938 | 0.8000 |
| ElasticNet | 0.0100 | 5.4256 | 0.2000 |
| ElasticNet | 0.0100 | 5.4090 | 0.5000 |
| ElasticNet | 0.0100 | 5.3965 | 0.8000 |
| ElasticNet | 0.0464 | 5.6226 | 0.2000 |
| ElasticNet | 0.0464 | 5.5500 | 0.5000 |
| ElasticNet | 0.0464 | 5.4658 | 0.8000 |
| ElasticNet | 0.2154 | 6.1680 | 0.2000 |
| ElasticNet | 0.2154 | 6.0133 | 0.5000 |
| ElasticNet | 0.2154 | 5.8384 | 0.8000 |
| ElasticNet | 1.0000 | 8.1326 | 0.2000 |
| ElasticNet | 1.0000 | 7.5858 | 0.5000 |
| ElasticNet | 1.0000 | 6.9346 | 0.8000 |
| ElasticNet | 4.6416 | 11.9578 | 0.2000 |
| ElasticNet | 4.6416 | 11.8208 | 0.5000 |
| ElasticNet | 4.6416 | 11.2114 | 0.8000 |
| ElasticNet | 21.5443 | 14.1897 | 0.2000 |
| ElasticNet | 21.5443 | 14.5147 | 0.5000 |
| ElasticNet | 21.5443 | 14.5551 | 0.8000 |
| ElasticNet | 100.0000 | 14.5551 | 0.2000 |
| ElasticNet | 100.0000 | 14.5551 | 0.5000 |
| ElasticNet | 100.0000 | 14.5551 | 0.8000 |
| Lasso | 0.0001 | 5.3945 |  |
| Lasso | 0.0005 | 5.3943 |  |
| Lasso | 0.0022 | 5.3936 |  |
| Lasso | 0.0100 | 5.3923 |  |
| Lasso | 0.0464 | 5.4139 |  |
| Lasso | 0.2154 | 5.6309 |  |
| Lasso | 1.0000 | 6.4877 |  |
| Lasso | 4.6416 | 10.1156 |  |
| Lasso | 21.5443 | 14.5551 |  |
| Lasso | 100.0000 | 14.5551 |  |
| Ridge | 0.0010 | 5.3946 |  |
| Ridge | 0.0046 | 5.3946 |  |
| Ridge | 0.0215 | 5.3946 |  |
| Ridge | 0.1000 | 5.3946 |  |
| Ridge | 0.4642 | 5.3945 |  |
| Ridge | 2.1544 | 5.3945 |  |
| Ridge | 10.0000 | 5.3953 |  |
| Ridge | 46.4159 | 5.4137 |  |
| Ridge | 215.4435 | 5.5613 |  |
| Ridge | 1000.0000 | 5.9957 |  |

Chosen Lasso alpha = 0.01. Coefficients set exactly to zero by Lasso: **9** — `num__items`, `num__hour_sin`, `num__restaurant_freq`, `cat__city_Delhi`, `cat__city_Mumbai`, `cat__city_Pune`, `cat__payment_mode_cod`, `cat__payment_mode_wallet`, `cat__cuisine_Pizza`. (ElasticNet zeroes 1.) A zeroed dummy means that category is no different from its baseline category; a zeroed numeric feature means it adds nothing once the others are known.

Why Lasso can and Ridge cannot: the L1 penalty |β| has a corner at zero, so the optimality condition is satisfied by β = 0 whenever the feature's correlation with the residual is smaller than α (soft-thresholding). The L2 penalty β² is smooth with zero slope at 0, so it only shrinks coefficients proportionally and never makes them exactly zero.

## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)

| random forest (200 trees, min_samples_leaf=10, max_features=0.5) | value |
|---|---|
| out-of-bag R² (80% part) | 0.8379 |
| R² on ETA validation split | 0.8353 |
| R² on test (reporting only) | 0.8330 |

The OOB estimate and the validation R² agree closely, so OOB is a trustworthy free validation estimate for bagged trees.

XGBoost with `early_stopping_rounds=50` evaluated on the same validation split: **best iteration = 157** (validation RMSE 5.494). Early stopping is used only in this single fit, never inside `cross_validate` or a search.

Top-5 features of the random forest:

| rank | impurity-based (encoded feature) | impurity importance | permutation (raw input column) | mean RMSE increase (min) |
|---|---|---|---|---|
| 1 | num__distance_km | 0.4571 | distance_km | 10.5226 |
| 2 | cat__distance_band_long | 0.1257 | restaurant_id | 2.7809 |
| 3 | num__avg_prep_min | 0.1254 | weather | 2.3666 |
| 4 | cat__distance_band_short | 0.0769 | order_ts | 0.7929 |
| 5 | num__dist_x_rain | 0.0656 | rider_load | 0.5974 |

They can disagree because impurity importance is computed on training data and favours continuous, high-cardinality features and splits correlated features' credit arbitrarily, whereas permutation importance measures the actual loss of validation accuracy when one raw column is shuffled (here a raw column such as `distance_km` also feeds `dist_x_rain` and `distance_band`, so its permutation importance includes them).

## 6. Validation protocol, tuning and experiment tracking

- Choices use 5-fold CV on the training set (`cv_rmse_*`) and the one ETA validation split (`val_rmse`, fit on the other 80%).
- Exhaustive grid search: kNN k (15 values) and the Ridge/Lasso/ElasticNet penalties. Randomised search: XGBoost, 20 sampled configurations (best: `{"colsample_bytree": 0.8832, "learning_rate": 0.0237, "max_depth": 3, "min_child_weight": 8, "n_estimators": 591, "subsample": 0.9754}`).
- `data_version` = SHA-256 of `data/train.csv` = `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.
- The model with the lowest mean CV RMSE was chosen (**Lasso**), refit on the full training set and scored on the test set exactly once (FINAL row).

| run_id | model | params_json | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 | notes |
|---|---|---|---|---|---|---|---|---|---|
| R01 | DummyRegressor(mean) | {"strategy": "mean"} | 14.555 | 0.291 | 14.309 |  |  |  | baseline |
| R02 | LinearRegression | {} | 5.395 | 0.161 | 5.410 |  |  |  |  |
| R03 | KNN(k=15) | {"n_neighbors": 15} | 7.304 | 0.250 | 7.251 |  |  |  | k chosen by exhaustive GridSearchCV over odd 3..31 |
| R04 | KNN(k=3) | {"n_neighbors": 3} | 8.074 | 0.145 | 7.987 |  |  |  | small-k contrast |
| R05 | Ridge | {"alpha": 2.154434690031882} | 5.394 | 0.161 | 5.409 |  |  |  | penalty chosen by GridSearchCV (log grid) |
| R06 | Lasso | {"alpha": 0.01} | 5.392 | 0.162 | 5.400 |  |  |  | penalty chosen by GridSearchCV (log grid) |
| R07 | ElasticNet | {"alpha": 0.002154434690031882, "l1_ratio": 0.8} | 5.394 | 0.161 | 5.406 |  |  |  | penalty chosen by GridSearchCV (log grid) |
| R08 | RandomForest | {"max_features": 0.5, "min_samples_leaf": 10, "n_estimators": 200, "oo | 5.858 | 0.169 | 5.806 |  |  |  |  |
| R09 | RandomForest(deep) | {"max_features": 0.5, "min_samples_leaf": 2, "n_estimators": 100} | 5.832 | 0.162 | 5.802 |  |  |  |  |
| R10 | XGBoost(early-stopped n) | {"colsample_bytree": 0.8, "learning_rate": 0.05, "max_depth": 4, "n_es | 5.526 | 0.168 | 5.494 |  |  |  | n_estimators fixed from the early-stopping fit on the ETA validation split |
| R11 | XGBoost(random-search best) | {"colsample_bytree": 0.8832, "learning_rate": 0.0237, "max_depth": 3,  | 5.505 | 0.181 | 5.482 |  |  |  | best of RandomizedSearchCV n_iter=20 |
| R12 | XGBoost(default) | {"defaults": true} | 5.960 | 0.178 | 5.964 |  |  |  |  |
| FINAL | Lasso | {"alpha": 0.01} | 5.392 | 0.162 | 5.400 | 5.559731281410423 | 4.149764301701058 | 0.8579047998229646 | chosen by lowest 5-fold CV RMSE; refit on full train; only row with test metrics |

## 7. Residual and segment analysis (test set)

Residual (actual − predicted): mean **0.014 min**, standard deviation **5.560 min**. Test RMSE 5.560, MAE 4.150, R² 0.8579.

By city:

| city | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| Bengaluru | 518.000 | 5.343 | -0.006 | 5.348 |
| Delhi | 450.000 | 5.430 | 0.188 | 5.433 |
| Hyderabad | 426.000 | 5.388 | -0.059 | 5.394 |
| Mumbai | 525.000 | 5.380 | 0.230 | 5.380 |
| Pune | 473.000 | 6.223 | -0.303 | 6.223 |

By distance band (cut points 3 km and 7 km; orders with missing distance reported separately):

| band | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| short (<3 km) | 943 | 4.356 | 0.118 | 4.357 |
| medium (3-7 km) | 1027 | 4.935 | -0.150 | 4.935 |
| long (>=7 km) | 331 | 6.269 | 0.181 | 6.276 |
| distance missing | 91 | 14.073 | 0.197 | 14.150 |

The spread of errors **grows with distance** (residual SD 4.36 → 4.94 → 6.28 min). This matches the heteroscedastic travel noise: a single point estimate is honest for short trips, but long trips should be shown as a range (for example the estimate ± 1 residual SD of the band) or padded. Orders with missing distance have RMSE 14.07 min — the worst segment, because the median imputation hides the single most important feature.

In business language: **a typical estimate is off by about 4.1 minutes** (MAE), and two-thirds of orders land within about ±5.6 minutes. Limitations: the model cannot see the realised kitchen delay or live traffic, so it is least reliable for long-distance trips and for orders whose distance failed to record; and it was trained on four months of synthetic data, so seasonal effects (monsoon, festivals) are not represented.

## 8. Artefact

- `models/eta_pipeline.joblib` — 3.7 KB (compress=3, limit 25 MB), first step `features` = `FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.
- SHA-256: `7476a9f3a6630f7d419e43aa581736f3c42823477b445181ac7d586b44d144de`.
- Reload check: the file was loaded back and predicted five test rows identically.
- **Security:** a joblib/pickle file can execute arbitrary code when loaded. Never load a model file from an untrusted source; verify the SHA-256 above before loading.
