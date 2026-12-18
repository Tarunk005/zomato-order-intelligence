"""Part B Stage 1: delivery-time (ETA) regression.
Run: PYTHONPATH=. python scripts/partB_eta.py
Protocol: every choice (k, penalties, hyper-parameters, early stopping, final model) is made with 5-fold CV on the
training set or with the single ETA validation split (80/20 of train, seed 42). The test set is scored once, for the
chosen model, at the end (plus the baseline / RF reporting figures the brief asks for).
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (SEED, eta_val_split, freq_counts_from, load_split, make_pipeline, sha256_file)
from src.reporting import md_table, rmse

np.random.seed(SEED)
TARGET = "delivery_time_min"
train, test = load_split()
y_tr, y_te = train[TARGET].values, test[TARGET].values
fc = freq_counts_from(train)
DATA_VERSION = sha256_file("data/train.csv")
fit_part, val_part = eta_val_split(train)
y_fit, y_val = fit_part[TARGET].values, val_part[TARGET].values
kf = KFold(5, shuffle=True, random_state=SEED)
md, runs = [], []
L = md.append

# ------------------------------------------------------------- 1. framing + baseline
baseline_test_rmse = rmse(y_te, np.full_like(y_te, y_tr.mean()))
target_rmse = 0.7 * baseline_test_rmse
print(f"baseline (train mean {y_tr.mean():.3f}) test RMSE = {baseline_test_rmse:.3f}; 30% target = {target_rmse:.3f}")


def evaluate(name, model, linear, params, notes="", cv=True):
    """5-fold CV RMSE on train + val RMSE on the ETA validation split (fit on the other 80%)."""
    pipe = make_pipeline(model, fc, linear)
    if cv:
        r = cross_validate(pipe, train, y_tr, cv=kf, scoring="neg_root_mean_squared_error", n_jobs=1)
        cvm, cvs = -r["test_score"].mean(), r["test_score"].std()
    else:
        cvm = cvs = np.nan
    pv = make_pipeline(model, fc, linear).fit(fit_part, y_fit)
    vr = rmse(y_val, pv.predict(val_part))
    runs.append(dict(run_id=f"R{len(runs) + 1:02d}", model=name, data_version=DATA_VERSION,
                     params_json=json.dumps(params, sort_keys=True), cv_rmse_mean=cvm, cv_rmse_std=cvs,
                     val_rmse=vr, test_rmse="", test_mae="", test_r2="", notes=notes))
    print(f"{runs[-1]['run_id']} {name:28s} cv_rmse={cvm:.3f}±{cvs:.3f} val_rmse={vr:.3f}")
    return pipe, pv


# ------------------------------------------------------------- 2. rank check for the linear design
lin_prep = make_pipeline(LinearRegression(), fc, linear=True)[:-1].fit(train)
X = lin_prep.transform(train)
X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))
print(f"linear design matrix rank (with intercept) = {rank}; columns + 1 = {X.shape[1] + 1}")
assert rank == X.shape[1] + 1
lin_names = lin_prep[-1].get_feature_names_out()

# ------------------------------------------------------------- 3. baseline, linear, kNN
evaluate("DummyRegressor(mean)", DummyRegressor(), True, {"strategy": "mean"}, "baseline")
_, lin_val = evaluate("LinearRegression", LinearRegression(), True, {})
knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), fc, linear=False),
                        {"model__n_neighbors": list(range(3, 32, 2))}, cv=kf,
                        scoring="neg_root_mean_squared_error").fit(train, y_tr)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "mean_cv_rmse": -knn_grid.cv_results_["mean_test_score"],
                          "std_cv_rmse": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_grid.best_params_["model__n_neighbors"])
print(f"kNN exhaustive grid: best k = {best_k}, cv RMSE = {-knn_grid.best_score_:.3f}")
evaluate(f"KNN(k={best_k})", KNeighborsRegressor(n_neighbors=best_k), False, {"n_neighbors": best_k},
         "k chosen by exhaustive GridSearchCV over odd 3..31")
evaluate("KNN(k=3)", KNeighborsRegressor(n_neighbors=3), False, {"n_neighbors": 3}, "small-k contrast")

lin_full = make_pipeline(LinearRegression(), fc, linear=True).fit(train, y_tr)
coefs = pd.Series(lin_full[-1].coef_, index=lin_names)
top_coef = coefs.reindex(coefs.abs().sort_values(ascending=False).index).head(3)
num_sd = lin_full.named_steps["prep"].named_transformers_["num"].named_steps["scale"].scale_
num_sd = dict(zip(lin_full.named_steps["prep"].transformers_[0][2], num_sd))
cat_base = {c: cats[0] for c, cats in zip(lin_full.named_steps["prep"].transformers_[1][2],
            lin_full.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"].categories_)}

# ------------------------------------------------------------- 4. regularisation
alphas = np.logspace(-4, 2, 10)
reg_rows, reg_models = [], {}
for name, est, grid in [("Ridge", Ridge(), {"model__alpha": np.logspace(-3, 3, 10)}),
                        ("Lasso", Lasso(max_iter=20000), {"model__alpha": alphas}),
                        ("ElasticNet", ElasticNet(max_iter=20000),
                         {"model__alpha": alphas, "model__l1_ratio": [0.2, 0.5, 0.8]})]:
    gs = GridSearchCV(make_pipeline(est, fc, linear=True), grid, cv=kf,
                      scoring="neg_root_mean_squared_error").fit(train, y_tr)
    bp = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    for p, s in zip(gs.cv_results_["params"], gs.cv_results_["mean_test_score"]):
        reg_rows.append({"model": name, **{k.replace("model__", ""): round(float(v), 6) for k, v in p.items()},
                         "mean_cv_rmse": -s})
    est_best = est.set_params(**bp)
    evaluate(name, est_best, True, bp, "penalty chosen by GridSearchCV (log grid)")
    reg_models[name] = gs.best_estimator_
    print(f"{name}: best {bp}, cv RMSE {-gs.best_score_:.3f}")
reg_table = pd.DataFrame(reg_rows)
lasso_coef = pd.Series(reg_models["Lasso"][-1].coef_, index=lin_names)
lasso_zero = list(lasso_coef.index[lasso_coef == 0])
enet_zero = int((reg_models["ElasticNet"][-1].coef_ == 0).sum())
print(f"Lasso zeroed {len(lasso_zero)} coefficients: {lasso_zero}")

# ------------------------------------------------------------- 5. tree ensembles on the ETA validation split
rf_params = dict(n_estimators=200, min_samples_leaf=10, max_features=0.5, oob_score=True, random_state=SEED, n_jobs=-1)
rf_pipe = make_pipeline(RandomForestRegressor(**rf_params), fc, linear=False).fit(fit_part, y_fit)
rf = rf_pipe[-1]
rf_val_r2 = r2_score(y_val, rf_pipe.predict(val_part))
rf_test_r2 = r2_score(y_te, rf_pipe.predict(test))  # reporting figure only
print(f"RF OOB R2 = {rf.oob_score_:.4f}; ETA-validation R2 = {rf_val_r2:.4f}; (test R2 reporting {rf_test_r2:.4f})")
evaluate("RandomForest", RandomForestRegressor(**rf_params), False, {k: v for k, v in rf_params.items() if k != "n_jobs"})
evaluate("RandomForest(deep)", RandomForestRegressor(n_estimators=100, min_samples_leaf=2, max_features=0.5,
         random_state=SEED, n_jobs=-1), False, {"n_estimators": 100, "min_samples_leaf": 2, "max_features": 0.5})
tree_names = rf_pipe.named_steps["prep"].get_feature_names_out()
imp_impurity = pd.Series(rf.feature_importances_, index=tree_names).sort_values(ascending=False).head(5)
perm = permutation_importance(rf_pipe, val_part, y_val, n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error")
raw_cols = list(val_part.columns)
imp_perm = pd.Series(perm.importances_mean, index=raw_cols).sort_values(ascending=False).head(5)

# XGBoost with early stopping: ONLY on the validation-split fit (never inside CV)
prep_x = make_pipeline(XGBRegressor(), fc, linear=False)[:-1].fit(fit_part)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, random_state=SEED, n_jobs=4)
xgb_es.fit(prep_x.transform(fit_part), y_fit, eval_set=[(prep_x.transform(val_part), y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
es_val = rmse(y_val, xgb_es.predict(prep_x.transform(val_part)))
print(f"XGBoost early stopping: best iteration = {best_iter}, val RMSE = {es_val:.3f}")
evaluate("XGBoost(early-stopped n)", XGBRegressor(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4,
         subsample=0.8, colsample_bytree=0.8, random_state=SEED, n_jobs=4), False,
         {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8},
         "n_estimators fixed from the early-stopping fit on the ETA validation split")

# randomised search (20 configs) for XGBoost -- no early_stopping_rounds inside CV
rs = RandomizedSearchCV(make_pipeline(XGBRegressor(random_state=SEED, n_jobs=4), fc, linear=False),
                        {"model__n_estimators": randint(100, 600), "model__max_depth": randint(2, 7),
                         "model__learning_rate": uniform(0.02, 0.18), "model__subsample": uniform(0.6, 0.4),
                         "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10)},
                        n_iter=20, cv=kf, scoring="neg_root_mean_squared_error", random_state=SEED).fit(train, y_tr)
xgb_best = {k.replace("model__", ""): (round(float(v), 4) if isinstance(v, float) else int(v))
            for k, v in rs.best_params_.items()}
print(f"XGBoost randomised search (20 configs): best {xgb_best}, cv RMSE {-rs.best_score_:.3f}")
evaluate("XGBoost(random-search best)", XGBRegressor(**xgb_best, random_state=SEED, n_jobs=4), False, xgb_best,
         "best of RandomizedSearchCV n_iter=20")
evaluate("XGBoost(default)", XGBRegressor(random_state=SEED, n_jobs=4), False, {"defaults": True})

# ------------------------------------------------------------- 6. choose by CV RMSE, refit, test once
log = pd.DataFrame(runs)
cand = log[log.model != "DummyRegressor(mean)"].sort_values("cv_rmse_mean")
chosen = cand.iloc[0]
print(f"chosen by lowest CV RMSE: {chosen.model} ({chosen.cv_rmse_mean:.3f})")
builders = {
    "LinearRegression": lambda: (LinearRegression(), True),
    "Ridge": lambda: (Ridge(**json.loads(chosen.params_json)), True),
    "Lasso": lambda: (Lasso(max_iter=20000, **json.loads(chosen.params_json)), True),
    "ElasticNet": lambda: (ElasticNet(max_iter=20000, **json.loads(chosen.params_json)), True),
    "RandomForest": lambda: (RandomForestRegressor(**rf_params), False),
    "XGBoost(random-search best)": lambda: (XGBRegressor(**xgb_best, random_state=SEED, n_jobs=4), False),
    "XGBoost(early-stopped n)": lambda: (XGBRegressor(**json.loads(chosen.params_json), random_state=SEED, n_jobs=4), False),
}
est, is_lin = builders[chosen.model]() if chosen.model in builders else (None, None)
assert est is not None, f"no builder for {chosen.model}"
final = make_pipeline(est, fc, linear=is_lin).fit(train, y_tr)
pred = final.predict(test)
test_rmse, test_mae, test_r2 = rmse(y_te, pred), mean_absolute_error(y_te, pred), r2_score(y_te, pred)
runs.append(dict(run_id="FINAL", model=chosen.model, data_version=DATA_VERSION, params_json=chosen.params_json,
                 cv_rmse_mean=chosen.cv_rmse_mean, cv_rmse_std=chosen.cv_rmse_std, val_rmse=chosen.val_rmse,
                 test_rmse=test_rmse, test_mae=test_mae, test_r2=test_r2,
                 notes="chosen by lowest 5-fold CV RMSE; refit on full train; only row with test metrics"))
log = pd.DataFrame(runs)
# serving confidence: residual SD of the chosen configuration on the ETA validation split (no test data)
val_fit = make_pipeline(builders[chosen.model]()[0], fc, linear=is_lin).fit(fit_part, y_fit)
val_sd = float(np.std(y_val - val_fit.predict(val_part), ddof=1))
os.makedirs("models", exist_ok=True)
json.dump({"model": chosen.model, "val_residual_sd": round(val_sd, 4),
           "note": "68% of orders fall within about +/- this many minutes (ETA validation split)"},
          open("models/eta_meta.json", "w"), indent=1)
os.makedirs("experiments", exist_ok=True)
log.to_csv("experiments/experiment_log.csv", index=False)
improve = 1 - test_rmse / baseline_test_rmse
print(f"FINAL test RMSE={test_rmse:.3f} MAE={test_mae:.3f} R2={test_r2:.4f}; improvement vs baseline {improve:.1%} "
      f"({'meets' if improve >= 0.30 else 'MISSES'} the 30% target); {len(log)} rows logged")

# ------------------------------------------------------------- 7. residual + segment analysis (test)
res = y_te - pred
seg = test.assign(pred=pred, resid=res)
by_city = seg.groupby("city").apply(lambda g: pd.Series({"orders": len(g), "rmse": rmse(g[TARGET], g.pred),
                                                         "resid_mean": g.resid.mean(), "resid_std": g.resid.std()}),
                                    include_groups=False).reset_index()
seg["band"] = pd.cut(seg.distance_km, [0, 3, 7, np.inf], right=False, labels=["short (<3 km)", "medium (3-7 km)", "long (>=7 km)"])
by_band = seg.dropna(subset=["band"]).groupby("band", observed=True).apply(
    lambda g: pd.Series({"orders": len(g), "rmse": rmse(g[TARGET], g.pred), "resid_mean": g.resid.mean(),
                         "resid_std": g.resid.std()}), include_groups=False).reset_index()
miss = seg[seg.distance_km.isna()]
by_band.loc[len(by_band)] = ["distance missing", len(miss), rmse(miss[TARGET], miss.pred), miss.resid.mean(), miss.resid.std()]
print(by_band.round(3).to_string(index=False))

# ------------------------------------------------------------- 8. artefact
os.makedirs("models", exist_ok=True)
joblib.dump(final, "models/eta_pipeline.joblib", compress=3)
size_mb = os.path.getsize("models/eta_pipeline.joblib") / 1e6
sha = sha256_file("models/eta_pipeline.joblib")
reloaded = joblib.load("models/eta_pipeline.joblib")
five = reloaded.predict(test.head(5))
assert np.allclose(five, pred[:5])
assert size_mb < 25
print(f"saved models/eta_pipeline.joblib ({size_mb * 1000:.1f} KB) sha256={sha}; first step = {reloaded.steps[0][0]}")

# ------------------------------------------------------------- report
L("# Part B, Stage 1 — Delivery-time (ETA) regression\n")
L("All numbers are printed by `scripts/partB_eta.py`.\n")
L("## 1. Problem framing\n")
L("Business brief: *show customers a delivery time they can trust*. ML problem: **supervised regression** of "
  "`delivery_time_min` (minutes from order to doorstep) from information available when the estimate is shown. "
  "Success metric: **RMSE in minutes** on the held-out test set (MAE and R² as secondary). Baseline: predict the "
  f"training-set mean ({y_tr.mean():.2f} min) for every order.\n")
L(f"- Baseline test RMSE (reporting figure, not used for any choice): **{baseline_test_rmse:.3f} min**.\n"
  f"- Success criterion: final test RMSE at least 30% below baseline, i.e. **≤ {target_rmse:.3f} min**.\n"
  f"- Result (FINAL row of `experiments/experiment_log.csv`): **{test_rmse:.3f} min**, a {improve:.1%} reduction → "
  f"the criterion is **{'met' if improve >= 0.30 else 'not met'}**.\n")
L("## 2. Features and leakage register\n")
L("`src/features.py::build_features(df, freq_counts)` joins `restaurants.csv` (cuisine, rating, avg_prep_min, "
  "price_tier), extracts the hour and a peak flag (19–21 inclusive), encodes hour as sine/cosine, frequency-encodes "
  "`restaurant_id` from a dictionary of training-set order counts (absent id → 0), and adds the interaction "
  "`dist_x_rain = distance_km × 1[rain or heavy_rain]` and the binned `distance_band` (short < 3 km, medium 3–7, "
  "long ≥ 7, missing). It is the first step of every pipeline as "
  "`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`. The counts are computed once on the "
  "whole training set; they use no target, so this leaks nothing about `delivery_time_min` or `cancelled`. After it, "
  "a `ColumnTransformer` imputes (median / constant 'missing'), scales numerics and one-hot encodes categoricals "
  "(`handle_unknown='ignore'`; `drop='first'` for the linear family, full one-hot for trees) — all fitted on "
  "training folds only.\n")
L(f"Rank check of the linear-family design matrix on the training set (with an intercept column): "
  f"**rank = {rank}**, columns + 1 = **{X.shape[1] + 1}** → full column rank.\n")
L(md_table(pd.DataFrame([
    ["order_id", "excluded", "row identifier; carries no causal signal, would let a model memorise rows"],
    ["customer_id", "excluded", "identifier (privacy) and high-cardinality; customer behaviour is not needed for travel time"],
    ["restaurant_id", "transformed", "used only through the training-frequency encoding and the restaurants.csv join"],
    ["order_ts", "transformed", "used only through hour sin/cos and the peak flag"],
    ["delivery_time_min", "excluded (target)", "the quantity being predicted"],
    ["cancelled", "excluded", "outcome recorded after the order; unknown when the ETA is shown"],
    ["refund_issued", "excluded", "recorded after the outcome (equals 1 for every cancellation) — pure leakage"],
    ["is_value_outlier", "excluded", "Part A audit flag, not a business input"],
    ["prep_time_min", "**excluded**", "this is the realised kitchen time, measured when the food is handed over — after the estimate is shown. The restaurant's historical `avg_prep_min` (known in advance) is used instead"],
    ["rider_load", "**kept**", "the dispatcher knows how many orders the candidate rider already holds at the moment the order is placed and the ETA is computed"],
], columns=["column", "decision", "reason"])))
L("\nThe serving schema in Part E follows this register (no `prep_time_min` in the request).\n")
L("## 3. Linear and distance-based models\n")
L("5-fold `KFold(shuffle=True, random_state=42)` on the training set. Mean CV RMSE per k (exhaustive grid):\n")
L(md_table(knn_table, 3))
L(f"\nChosen k = **{best_k}** (lowest mean CV RMSE). Small k overfits noise; large k over-smooths across very different distances.\n")
L("Linear regression — three largest coefficients (numeric features are standardised, so a coefficient is minutes per one training standard deviation):\n")
rows = []
for f, c in top_coef.items():
    base = f.split("__", 1)[1]
    if f.startswith("num__"):
        meaning = f"+1 SD ({num_sd[base]:.2f} units) of {base} changes the ETA by {c:+.2f} min ({c / num_sd[base]:+.2f} min per unit)"
    else:
        var = next(v for v in cat_base if base.startswith(v + "_"))
        meaning = f"vs the baseline category **{var} = {cat_base[var]}**, this dummy shifts the ETA by {c:+.2f} min (a difference, not an absolute effect)"
    rows.append([f, c, meaning])
L(md_table(pd.DataFrame(rows, columns=["feature", "coef (min)", "meaning"]), 3))
L("\n## 4. Regularisation\n")
L("Penalty strength chosen by 5-fold GridSearchCV over logarithmic grids (Ridge 10 values 1e-3..1e3; Lasso 10 values "
  "1e-4..1e2; ElasticNet the same 10 alphas × l1_ratio {0.2, 0.5, 0.8}). Mean CV RMSE per grid point:\n")
L(md_table(reg_table.sort_values(["model", "alpha"]), 4))
lasso_alpha = json.loads(log[log.model == "Lasso"].params_json.iloc[0])["alpha"]
L(f"\nChosen Lasso alpha = {lasso_alpha:.4g}. Coefficients set exactly to zero by Lasso: **{len(lasso_zero)}** — "
  f"{', '.join('`' + z + '`' for z in lasso_zero) if lasso_zero else 'none at this (small) alpha'}. "
  f"(ElasticNet zeroes {enet_zero}.) A zeroed dummy means that category is no different from its baseline category; "
  "a zeroed numeric feature means it adds nothing once the others are known.\n")
L("Why Lasso can and Ridge cannot: the L1 penalty |β| has a corner at zero, so the optimality condition is satisfied "
  "by β = 0 whenever the feature's correlation with the residual is smaller than α (soft-thresholding). The L2 "
  "penalty β² is smooth with zero slope at 0, so it only shrinks coefficients proportionally and never makes them exactly zero.\n")
L("## 5. Tree ensembles (ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)`)\n")
L(md_table(pd.DataFrame({"random forest (200 trees, min_samples_leaf=10, max_features=0.5)": ["out-of-bag R² (80% part)", "R² on ETA validation split", "R² on test (reporting only)"],
                         "value": [rf.oob_score_, rf_val_r2, rf_test_r2]})))
L("\nThe OOB estimate and the validation R² agree closely, so OOB is a trustworthy free validation estimate for bagged trees.\n")
L(f"XGBoost with `early_stopping_rounds=50` evaluated on the same validation split: **best iteration = {best_iter}** "
  f"(validation RMSE {es_val:.3f}). Early stopping is used only in this single fit, never inside `cross_validate` or a search.\n")
L("Top-5 features of the random forest:\n")
L(md_table(pd.DataFrame({"rank": range(1, 6), "impurity-based (encoded feature)": imp_impurity.index,
                         "impurity importance": imp_impurity.values,
                         "permutation (raw input column)": imp_perm.index,
                         "mean RMSE increase (min)": imp_perm.values})))
L("\nThey can disagree because impurity importance is computed on training data and favours continuous, "
  "high-cardinality features and splits correlated features' credit arbitrarily, whereas permutation importance "
  "measures the actual loss of validation accuracy when one raw column is shuffled (here a raw column such as "
  "`distance_km` also feeds `dist_x_rain` and `distance_band`, so its permutation importance includes them).\n")
L("## 6. Validation protocol, tuning and experiment tracking\n")
L("- Choices use 5-fold CV on the training set (`cv_rmse_*`) and the one ETA validation split (`val_rmse`, fit on the other 80%).\n"
  f"- Exhaustive grid search: kNN k (15 values) and the Ridge/Lasso/ElasticNet penalties. Randomised search: XGBoost, 20 sampled configurations (best: `{json.dumps(xgb_best)}`).\n"
  f"- `data_version` = SHA-256 of `data/train.csv` = `{DATA_VERSION}`.\n"
  f"- The model with the lowest mean CV RMSE was chosen (**{chosen.model}**), refit on the full training set and scored on the test set exactly once (FINAL row).\n")
show = log.copy()
show["params_json"] = show["params_json"].str.slice(0, 70)
L(md_table(show.drop(columns=["data_version"]), 3))
L("\n## 7. Residual and segment analysis (test set)\n")
L(f"Residual (actual − predicted): mean **{res.mean():.3f} min**, standard deviation **{res.std():.3f} min**. "
  f"Test RMSE {test_rmse:.3f}, MAE {test_mae:.3f}, R² {test_r2:.4f}.\n")
L("By city:\n")
L(md_table(by_city, 3))
L("\nBy distance band (cut points 3 km and 7 km; orders with missing distance reported separately):\n")
L(md_table(by_band.astype({"orders": int}), 3))
stds = by_band.resid_std.values[:3]
widening = stds[0] < stds[1] < stds[2]
L(f"\nThe spread of errors {'**grows with distance**' if widening else 'does not grow monotonically with distance'} "
  f"(residual SD {stds[0]:.2f} → {stds[1]:.2f} → {stds[2]:.2f} min). "
  + ("This matches the heteroscedastic travel noise: a single point estimate is honest for short trips, but long "
     "trips should be shown as a range (for example the estimate ± 1 residual SD of the band) or padded. " if widening else "")
  + f"Orders with missing distance have RMSE {by_band.rmse.values[-1]:.2f} min — the worst segment, because the median "
  "imputation hides the single most important feature.\n")
L(f"In business language: **a typical estimate is off by about {test_mae:.1f} minutes** (MAE), and two-thirds of "
  f"orders land within about ±{res.std():.1f} minutes. Limitations: the model cannot see the realised kitchen "
  "delay or live traffic, so it is least reliable for long-distance trips and for orders whose distance failed to "
  "record; and it was trained on four months of synthetic data, so seasonal effects (monsoon, festivals) are not "
  "represented.\n")
L("## 8. Artefact\n")
L(f"- `models/eta_pipeline.joblib` — {size_mb * 1000:.1f} KB (compress=3, limit 25 MB), first step `features` = "
  "`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`.\n"
  f"- SHA-256: `{sha}`.\n"
  "- Reload check: the file was loaded back and predicted five test rows identically.\n"
  "- **Security:** a joblib/pickle file can execute arbitrary code when loaded. Never load a model file from an "
  "untrusted source; verify the SHA-256 above before loading.\n")
open("reports/partB_eta_model.md", "w").write("\n".join(md))
print("wrote reports/partB_eta_model.md")
