"""Part E: latency/monitoring run, drift, fairness, privacy, oversight bands, model cards and the Part E report.
Run: PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
(The 200-request load test uses ZOMATO_LLM=stub-free endpoints only: /predict/eta and /predict/cancel-risk.)
"""
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from mlops.drift import drift_table, shifted_copy
from src.features import RAW_INPUTS, sha256_file
from src.reporting import md_table, rmse

SEED = 42
np.random.seed(SEED)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
thr_info = json.load(open("models/cancel_threshold.json"))
THR = thr_info["threshold"]
md = []
L = md.append

# ------------------------------------------------------------- 4. monitoring: 200 simulated requests
os.makedirs("logs", exist_ok=True)
if os.path.exists("logs/predictions.jsonl"):
    os.remove("logs/predictions.jsonl")
from fastapi.testclient import TestClient  # noqa: E402
from app.main import MONITOR, app  # noqa: E402

complete = test.dropna(subset=RAW_INPUTS).sample(100, random_state=SEED)


def body(r):
    return {"restaurant_id": int(r.restaurant_id), "order_ts": str(r.order_ts), "city": r.city, "items": int(r["items"]),
            "order_value_inr": float(r.order_value_inr), "distance_km": float(r.distance_km),
            "rider_load": int(r.rider_load), "weather": r.weather, "payment_mode": r.payment_mode,
            "promo_used": int(r.promo_used)}


with TestClient(app) as client:
    for _, r in complete.iterrows():
        assert client.post("/predict/eta", json=body(r)).status_code == 200
        assert client.post("/predict/cancel-risk", json=body(r)).status_code == 200
    snap = client.get("/metrics").json()
lat = snap["latency_ms"]
lines = open("logs/predictions.jsonl").read().splitlines()
assert len(lines) == 200
for ln in lines:
    obj = json.loads(ln)
    assert set(obj) == {"timestamp", "endpoint", "model_version", "prediction", "confidence", "latency_ms"}
print(f"200 requests: P50 {lat['p50']:.2f} ms, P95 {lat['p95']:.2f} ms, P99 {lat['p99']:.2f} ms; "
      f"counter {snap['total_predictions']} predictions / {snap['total_errors']} errors; "
      f"gauge flagged share (last 100 cancel-risk) {snap['cancel_flagged_share_last_100']:.2f}")
json.dump({"latency": lat, "snapshot": snap, "sample_lines": lines[:20]}, open("logs/load_test_summary.json", "w"), indent=1)

# ------------------------------------------------------------- 5. drift
dt_a = drift_table(train, test)
shifted, hr0, hr_target, n_relab = shifted_copy(test)
dt_b = drift_table(train, shifted)
print(f"shift: heavy_rain {hr0} -> {hr_target} rows ({n_relab} relabelled of {len(test)})")
print(dt_a[["feature", "PSI bins", "PSI", "status"]].round(4).to_string(index=False))
print(dt_b[["feature", "PSI bins", "PSI", "status"]].round(4).to_string(index=False))
assert dt_a.PSI.max() < 0.2 and dt_b.set_index("feature").loc["distance_km", "PSI"] > 0.2
miss_ref, miss_test = int(train.weather.isna().sum()), int(test.weather.isna().sum())

# ------------------------------------------------------------- 6(i). fairness at the chosen threshold
cancel = __import__("joblib").load("models/cancel_pipeline.joblib")
p = cancel.predict_proba(test)[:, 1]
pred = (p >= THR).astype(int)
y = test.cancelled.values
frows = []
for c in sorted(test.city.unique()):
    m = test.city.values == c
    yc, pc = y[m], pred[m]
    tp = int(((pc == 1) & (yc == 1)).sum()); fp = int(((pc == 1) & (yc == 0)).sum())
    frows.append({"city": c, "orders": int(m.sum()), "positives": int(yc.sum()), "selection rate": pc.mean(),
                  "TPR": tp / yc.sum(), "FPR": fp / (yc == 0).sum(), "precision": tp / pc.sum() if pc.sum() else 0.0})
fair = pd.DataFrame(frows)
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair.TPR.max() - fair.TPR.min()
sel_ratio = fair["selection rate"].min() / fair["selection rate"].max()
print(fair.round(4).to_string(index=False))
print(f"DPD {dpd:.4f}, EOD {eod:.4f}, selection ratio {sel_ratio:.4f} ({'FLAG' if sel_ratio < 0.8 else 'ok'})")

# ------------------------------------------------------------- 6(iv). oversight bands from the cost sweep
oof = np.load("models/cancel_oof_best.npy")
ytr = train.cancelled.values
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)


def best_thr(fp_cost):
    costs = [(120 * ((oof < t) & (ytr == 1)).sum() + fp_cost * ((oof >= t) & (ytr == 0)).sum()) for t in grid]
    return float(grid[int(np.argmin(costs))])


HUMAN_CALL_COST = 60
t_low, t_high = THR, best_thr(HUMAN_CALL_COST)
bands = [("low", f"p < {t_low:.2f}", 0, t_low, "no action", 0),
         ("medium", f"{t_low:.2f} ≤ p < {t_high:.2f}", t_low, t_high, "proactive confirmation message", 15),
         ("high", f"p ≥ {t_high:.2f}", t_high, 1.01, "human support call", HUMAN_CALL_COST)]
orows = []
for name, rng_, lo, hi, action, unit in bands:
    m_tr = (oof >= lo) & (oof < hi); m_te = (p >= lo) & (p < hi)
    orows.append({"band": name, "probability range": rng_, "action": action,
                  "orders per 1,000 (train OOF)": m_tr.mean() * 1000, "orders per 1,000 (test)": m_te.mean() * 1000,
                  "cancel rate in band (test)": y[m_te].mean() if m_te.any() else 0.0,
                  "contact cost INR per 1,000 orders (test)": m_te.mean() * 1000 * unit})
over = pd.DataFrame(orows)
print(over.round(2).to_string(index=False))

# ------------------------------------------------------------- 6(ii). privacy inventory
files = {"orders.csv": pd.read_csv("data/orders.csv", nrows=1).columns, "restaurants.csv": pd.read_csv("data/restaurants.csv", nrows=1).columns,
         "customers.csv": pd.read_csv("data/customers.csv", nrows=1).columns, "anomaly_truth.csv": pd.read_csv("data/anomaly_truth.csv", nrows=1).columns,
         "interactions.csv": pd.read_csv("data/interactions.csv", nrows=1).columns, "tickets.csv": pd.read_csv("data/tickets.csv", nrows=1).columns,
         "help_center.json": ["doc_id", "text"], "golden_set.json": ["question", "expected_doc_id"]}
cls = {
    ("orders.csv", "order_id"): ("direct identifier", "uniquely identifies a transaction and links to one person"),
    ("orders.csv", "customer_id"): ("direct identifier", "persistent customer key"),
    ("orders.csv", "restaurant_id"): ("quasi-identifier", "with time and city narrows down a customer"),
    ("orders.csv", "order_ts"): ("quasi-identifier", "exact time of activity; habits reveal identity"),
    ("orders.csv", "city"): ("quasi-identifier", "location"),
    ("orders.csv", "distance_km"): ("quasi-identifier", "with restaurant_id approximates the home address"),
    ("orders.csv", "payment_mode"): ("quasi-identifier", "behavioural attribute; combinable"),
    ("orders.csv", "order_value_inr"): ("quasi-identifier", "unusual values single people out"),
    ("customers.csv", "customer_id"): ("direct identifier", "persistent customer key"),
    ("customers.csv", "city"): ("quasi-identifier", "location"),
    ("customers.csv", "late_night_share"): ("quasi-identifier", "behavioural profile"),
    ("customers.csv", "monthly_orders"): ("quasi-identifier", "behavioural profile"),
    ("customers.csv", "avg_order_value_inr"): ("quasi-identifier", "spending profile"),
    ("customers.csv", "promo_share"): ("quasi-identifier", "behavioural profile"),
    ("interactions.csv", "user_id"): ("direct identifier", "persistent panel user key"),
    ("interactions.csv", "restaurant_id"): ("quasi-identifier", "taste profile across ratings"),
    ("interactions.csv", "rating"): ("quasi-identifier", "the rating vector is a fingerprint in sparse data"),
    ("anomaly_truth.csv", "order_id"): ("direct identifier", "order key"),
    ("tickets.csv", "ticket_id"): ("direct identifier", "ticket key linkable to an account"),
    ("tickets.csv", "text"): ("quasi-identifier", "free text can contain names, phones, addresses"),
    ("restaurants.csv", "restaurant_id"): ("non-identifying", "business, not a person"),
}
prows = []
for f, cols in files.items():
    for c in cols:
        k, why = cls.get((f, c), ("non-identifying", "operational or business attribute; not about a person"))
        prows.append({"file": f, "column / key": c, "class": k, "reason": why})
priv = pd.DataFrame(prows)

# ------------------------------------------------------------- metrics for model cards
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log.run_id == "FINAL"].iloc[0]
eta = __import__("joblib").load("models/eta_pipeline.joblib")
pe = eta.predict(test)
eta_city = test.assign(p=pe).groupby("city").apply(lambda g: rmse(g.delivery_time_min, g.p), include_groups=False)
eta_w = test.assign(p=pe, w=test.weather.fillna("missing")).groupby("w").apply(lambda g: rmse(g.delivery_time_min, g.p), include_groups=False)
pr_auc = average_precision_score(y, p)
tp = int(((pred == 1) & (y == 1)).sum()); fp_ = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
cost_1000 = (120 * fn + 15 * fp_) / len(y) * 1000

# ------------------------------------------------------------- model cards
eta_card = f"""# Model card — ETA (delivery-time) model

- **Model:** `{final.model}` pipeline, `models/eta_pipeline.joblib` (SHA-256 `{sha256_file('models/eta_pipeline.joblib')}`). First step: `build_features` with training-set restaurant frequency counts.
- **Intended use:** the delivery-time estimate shown to a customer when an order is placed, for orders in the five launch cities. Not for rider pay, penalties or performance management of riders or restaurants.
- **Training data:** `data/train.csv` — {len(train):,} cleaned synthetic orders (Jan–Apr 2026), SHA-256 `{final.data_version[:16]}…`. Inputs: distance, rider load, items, basket value, promo, restaurant attributes (rating, avg prep time, price tier, cuisine), hour (sin/cos, peak flag), weather, city, payment mode, restaurant frequency. `prep_time_min` is excluded (not known when the estimate is shown).

## Metrics (test set, {len(test):,} orders)

| metric | value |
|---|---|
| RMSE (min) | {final.test_rmse:.3f} |
| MAE (min) | {final.test_mae:.3f} |
| R² | {final.test_r2:.4f} |
| baseline RMSE (train mean) | {rmse(test.delivery_time_min, np.full(len(test), train.delivery_time_min.mean())):.3f} |

By city (RMSE, min): {', '.join(f'{k} {v:.2f}' for k, v in eta_city.items())}.
By weather (RMSE, min): {', '.join(f'{k} {v:.2f}' for k, v in eta_w.items())}.
Distance bands and the distance-missing segment: see `reports/partB_eta_model.md` §7.

## Limitations
- Error grows with distance; orders with a missing distance are by far the least reliable (median-imputed distance).
- Synthetic, four-month data: no festivals, monsoon season, road closures or live traffic.
- Assumes the rider-load value is available at order time; if dispatch happens later, the estimate should be refreshed.

## Ethical considerations
- An optimistic ETA shifts frustration onto riders; present long-distance estimates as a range.
- Do not use ETA residuals to rate individual riders — the model does not see traffic or restaurant hand-over delays.
- Monitor RMSE by city monthly so no city systematically receives worse estimates.
"""
cancel_card = f"""# Model card — Cancellation-risk model

- **Model:** `{thr_info['model']}` pipeline, `models/cancel_pipeline.joblib` (SHA-256 `{sha256_file('models/cancel_pipeline.joblib')}`); threshold **{THR:.2f}** from `models/cancel_threshold.json`, chosen on training out-of-fold probabilities to minimise 120·FN + 15·FP.
- **Intended use:** decide which new orders get a proactive confirmation (see the oversight bands in `reports/partE_serving_and_responsible_ai.md`). Not for refusing service, changing prices, or restricting payment options for individuals.
- **Training data:** `data/train.csv` ({len(train):,} orders, {train.cancelled.mean():.2%} cancelled). Leak-free features only (no `refund_issued`, no `delivery_time_min`, no `prep_time_min`).

## Metrics (test set, {len(test):,} orders, {int(y.sum())} cancellations)

| metric | value |
|---|---|
| PR-AUC | {pr_auc:.4f} (no-skill {y.mean():.4f}) |
| recall @ {THR:.2f} | {tp / (tp + fn):.4f} |
| precision @ {THR:.2f} | {tp / (tp + fp_) if tp + fp_ else 0:.4f} |
| expected cost (INR / 1,000 orders) | {cost_1000:.1f} |

By city (selection rate / TPR / FPR / precision): see the fairness table in `reports/partE_serving_and_responsible_ai.md`; selection ratio {sel_ratio:.3f}.

## Limitations
- Positives are rare (~6.5%), so per-city metrics rest on ~20–40 cancellations each and are noisy.
- Precision is low by design (a false alarm is cheap); a flag is a reason to confirm, not a prediction that the customer will cancel.
- Cash on delivery is a strong driver; the association is not causal (Part A chi-square test).

## Ethical considerations
- Payment mode and basket value can proxy for income; flagged customers must never get a worse service, only a confirmation.
- Human review is required for the highest-risk band; customers can always proceed with their order.
- Re-check fairness and the threshold whenever costs or the city mix change.
"""
open("docs/model_card_eta.md", "w").write(eta_card)
open("docs/model_card_cancel_risk.md", "w").write(cancel_card)

# ------------------------------------------------------------- report
L("# Part E — Serving, MLOps, monitoring and responsible AI\n")
L("Numbers are printed by `scripts/partE_serving_and_responsible_ai.py`; command outputs (API checks, Docker, gates) "
  "are pasted in `docs/verification_log.md`.\n")
L("## 1. API (`app/main.py`)\n")
L("Endpoints: `GET /`, `GET /health` → `{\"status\": \"ok\"}`, `GET /info` (model names, versions = `eta-`/`cancel-` + first 12 hex "
  "of the file SHA-256, raw inputs and feature lists), `GET /metrics`, `POST /predict/eta` → `eta_minutes`, `model_version`; "
  "`POST /predict/cancel-risk` → `cancel_probability`, `flag`, `threshold`, `model_version`; `POST /support/ask` → `answer`, "
  "`refused`, `sources`, `guardrails` (harm policy → injection check → retrieval + similarity threshold → output guard). "
  "Pydantic models validate every body (`items ≥ 1`, `weather ∈ {clear, rain, heavy_rain}`, five cities, extra fields "
  "forbidden). Both pipelines are loaded once in the lifespan start-up and start with the training `build_features` step, "
  "so serving cannot drift from training. The request schema has no `prep_time_min`, following the leakage register. "
  "`tests/api_checks.py` asserts 200s, a 422 for `items = 0`, API = offline predictions within 1e-9 for five complete "
  "test rows, and a refused injection.\n")
L("## 2. Packaging\n")
L("`requirements.txt` (pinned), `.gitignore` (`__pycache__/`, `.venv/`, `chroma_store/`, `logs/`), `.dockerignore`, and a "
  "`Dockerfile` (python:3.12-slim, `WORKDIR /app`, requirements copied and installed before the code, CPU-only torch via "
  "`--extra-index-url`, `uvicorn app.main:app --host 0.0.0.0 --port 8000`). Build/run evidence is in the verification log.\n")
L("## 3. Release gates (`mlops/pipeline_gates.py`)\n")
L("Data gate (no missing value after the pipeline's imputation, exact feature count, binary target, no constant feature, "
  "minority share ≥ `--min-minority`), model gate (ETA RMSE ≥ 30% below baseline, PR-AUC ≥ 2 × positive rate, no NaN "
  "probabilities), output gate (labels ⊂ {0, 1}, all ETAs positive). Exit status 1 on any failure. The minority-share "
  "threshold is a command-line parameter because a cancellation rate of ~6.5% is the natural state of this business, so a "
  "generic 5% floor must be tunable (and relaxed for even rarer events) rather than block every release of a correct model.\n")
L("## 4. Structured logging and metrics\n")
L("Each prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `endpoint`, "
  "`model_version`, `prediction`, `confidence` (cancel: max(p, 1−p); ETA: validation residual SD in minutes; assistant: "
  "top retrieval similarity) and `latency_ms` — never the request body, identifiers or keys. `mlops/monitoring.py` keeps a "
  "counter (predictions, errors), a gauge (flagged share of the last 100 cancel-risk predictions) and the latency list.\n")
L(md_table(pd.DataFrame([{"requests": 200, "P50 (ms)": lat["p50"], "P95 (ms)": lat["p95"], "P99 (ms)": lat["p99"],
                          "errors": snap["total_errors"], "flagged share, last 100 cancel-risk": snap["cancel_flagged_share_last_100"]}]), 2))
L("\nThe P99 matters more than the average because one order in a hundred hitting the slow tail is still thousands of "
  "customers an hour at this scale, and the average hides those stalls (and the checkout path waits for the slowest call).\n")
L("## 5. Drift detection (`mlops/drift.py`)\n")
L(f"Reference = `data/train.csv` ({len(train):,} rows, {miss_ref} with missing weather). KS two-sample test plus PSI with 10 "
  f"reference-quantile bins (duplicate edges dropped; empty bins get 1e-4); weather PSI over clear / rain / heavy_rain / "
  f"missing. Status: PSI < 0.1 no drift, 0.1–0.2 monitor, > 0.2 significant drift.\n")
L(f"### (a) train vs test ({len(test):,} rows, {miss_test} missing weather)\n")
L(md_table(dt_a, 4))
L(f"\n### (b) train vs shifted test (distance + 4 km; {n_relab} rows relabelled so heavy_rain goes {hr0} → {hr_target} = 25%)\n")
L(md_table(dt_b, 4))
L("\nThe unshifted test set shows no PSI above 0.2; the shifted set shows significant drift on `distance_km` and weather. "
  "Note how KS p-values flag even tiny shifts on large samples while PSI measures their size.\n")
L("**Retraining rule.** Any model feature with PSI > 0.2 for two consecutive weekly windows, or a weekly ETA RMSE more than "
  "15% above the release value, triggers a retrain on the latest 16 weeks of data, which must pass all release gates before "
  "it replaces the current model. PSI between 0.1 and 0.2 opens an investigation ticket but does not retrain automatically.\n")
L("## 6. Responsible AI\n")
L(f"### (i) Fairness of cancel-risk flags by city (test set, threshold {THR:.2f})\n")
L(md_table(fair, 4))
L(f"\n- Demographic parity difference (max − min selection rate) = **{dpd:.4f}**\n- Equal-opportunity difference (max − min TPR) = "
  f"**{eod:.4f}**\n- Selection ratio (min / max selection rate) = **{sel_ratio:.4f}** → "
  f"{'**below 0.80: flagged**' if sel_ratio < 0.8 else 'above 0.80: not flagged'}.\n")
L(f"Interpretation: each city has only {fair.positives.min()}–{fair.positives.max()} cancellations in the test set, so a TPR "
  "difference of this size can come from a handful of orders; the gaps should be re-measured on more data before acting. "
  "City enters the model as a one-hot input, but the SHAP ranking in Part B is dominated by rider load, distance, basket value, "
  "cash-on-delivery and promo use, so the gaps mostly reflect each city's order mix rather than the city label. Mitigation: per-city thresholds chosen so that each city's TPR matches the overall TPR "
  "(equal opportunity); trade-off: total cost rises slightly and different customers face different cut-offs, which must "
  "be documented and justified.\n")
L("### (ii) Privacy\n")
L(md_table(priv))
L("\nPseudonymisation replaces identifiers with a consistent token (e.g. a keyed hash) so records can still be linked by "
  "whoever holds the key; anonymisation removes or transforms data irreversibly so no one can re-identify a person. "
  "**Decision:** prediction logs store **no identifiers at all** — only endpoint, model version, prediction, confidence, "
  "latency and timestamp. Monitoring, drift and latency analysis do not need to know who ordered; if order-level debugging "
  "is ever required, a pseudonymised order token (HMAC with a rotated secret kept outside the log store) would be added, "
  "never the raw customer_id, phone or address.\n")
L("### (iii) Documentation\n")
L("`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` (generated by this script with the metrics above) and "
  "`docs/decisions.md` (decision records and risk register).\n")
L("### (iv) Human oversight\n")
L(f"Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: {t_low:.2f} is the cost-optimal "
  f"threshold with a confirmation costing INR 15; {t_high:.2f} is the optimum of the same sweep when the contact is a human "
  f"call assumed to cost INR {HUMAN_CALL_COST}.\n")
L(md_table(over, 2))
L("\nCost implication: only the medium and high bands generate contact costs; a missed cancellation costs INR 120, so the "
  "high band — where the cancel rate is highest — is where a human's time pays back.\n")
open("reports/partE_serving_and_responsible_ai.md", "w").write("\n".join(md))
print("wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, docs/model_card_cancel_risk.md")
