# Part E — Serving, MLOps, monitoring and responsible AI

Numbers are printed by `scripts/partE_serving_and_responsible_ai.py`; command outputs (API checks, Docker, gates) are pasted in `docs/verification_log.md`.

## 1. API (`app/main.py`)

Endpoints: `GET /`, `GET /health` → `{"status": "ok"}`, `GET /info` (model names, versions = `eta-`/`cancel-` + first 12 hex of the file SHA-256, raw inputs and feature lists), `GET /metrics`, `POST /predict/eta` → `eta_minutes`, `model_version`; `POST /predict/cancel-risk` → `cancel_probability`, `flag`, `threshold`, `model_version`; `POST /support/ask` → `answer`, `refused`, `sources`, `guardrails` (harm policy → injection check → retrieval + similarity threshold → output guard). Pydantic models validate every body (`items ≥ 1`, `weather ∈ {clear, rain, heavy_rain}`, five cities, extra fields forbidden). Both pipelines are loaded once in the lifespan start-up and start with the training `build_features` step, so serving cannot drift from training. The request schema has no `prep_time_min`, following the leakage register. `tests/api_checks.py` asserts 200s, a 422 for `items = 0`, API = offline predictions within 1e-9 for five complete test rows, and a refused injection.

## 2. Packaging

`requirements.txt` (pinned), `.gitignore` (`__pycache__/`, `.venv/`, `chroma_store/`, `logs/`), `.dockerignore`, and a `Dockerfile` (python:3.12-slim, `WORKDIR /app`, requirements copied and installed before the code, CPU-only torch via `--extra-index-url`, `uvicorn app.main:app --host 0.0.0.0 --port 8000`). Build/run evidence is in the verification log.

## 3. Release gates (`mlops/pipeline_gates.py`)

Data gate (no missing value after the pipeline's imputation, exact feature count, binary target, no constant feature, minority share ≥ `--min-minority`), model gate (ETA RMSE ≥ 30% below baseline, PR-AUC ≥ 2 × positive rate, no NaN probabilities), output gate (labels ⊂ {0, 1}, all ETAs positive). Exit status 1 on any failure. The minority-share threshold is a command-line parameter because a cancellation rate of ~6.5% is the natural state of this business, so a generic 5% floor must be tunable (and relaxed for even rarer events) rather than block every release of a correct model.

## 4. Structured logging and metrics

Each prediction appends one JSON line to `logs/predictions.jsonl` (gitignored) with `timestamp`, `endpoint`, `model_version`, `prediction`, `confidence` (cancel: max(p, 1−p); ETA: validation residual SD in minutes; assistant: top retrieval similarity) and `latency_ms` — never the request body, identifiers or keys. `mlops/monitoring.py` keeps a counter (predictions, errors), a gauge (flagged share of the last 100 cancel-risk predictions) and the latency list.

| requests | P50 (ms) | P95 (ms) | P99 (ms) | errors | flagged share, last 100 cancel-risk |
|---|---|---|---|---|---|
| 200 | 28.84 | 33.28 | 42.30 | 0 | 0.14 |

The P99 matters more than the average because one order in a hundred hitting the slow tail is still thousands of customers an hour at this scale, and the average hides those stalls (and the checkout path waits for the slowest call).

## 5. Drift detection (`mlops/drift.py`)

Reference = `data/train.csv` (9,568 rows, 193 with missing weather). KS two-sample test plus PSI with 10 reference-quantile bins (duplicate edges dropped; empty bins get 1e-4); weather PSI over clear / rain / heavy_rain / missing. Status: PSI < 0.1 no drift, 0.1–0.2 monitor, > 0.2 significant drift.

### (a) train vs test (2,392 rows, 46 missing weather)

| feature | model feature | KS statistic | KS p-value | PSI bins | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 0.9996 | 6 | 0.0007 | no drift |
| order_value_inr | yes | 0.0133 | 0.8861 | 10 | 0.0017 | no drift |
| distance_km | yes | 0.0142 | 0.8471 | 10 | 0.0031 | no drift |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 10 | 0.0030 | no drift |
| rider_load | yes | 0.0048 | 1.0000 | 5 | 0.0009 | no drift |
| promo_used | yes | 0.0080 | 0.9996 | 1 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes |  |  | 4 | 0.0007 | no drift |

### (b) train vs shifted test (distance + 4 km; 414 rows relabelled so heavy_rain goes 184 → 598 = 25%)

| feature | model feature | KS statistic | KS p-value | PSI bins | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 0.0080 | 0.9996 | 6 | 0.0007 | no drift |
| order_value_inr | yes | 0.0133 | 0.8861 | 10 | 0.0017 | no drift |
| distance_km | yes | 0.6178 | 0.0000 | 10 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 0.0144 | 0.8324 | 10 | 0.0030 | no drift |
| rider_load | yes | 0.0048 | 1.0000 | 5 | 0.0009 | no drift |
| promo_used | yes | 0.0080 | 0.9996 | 1 | 0.0000 | no drift |
| weather (4 categories incl. missing) | yes |  |  | 4 | 0.2326 | significant drift |

The unshifted test set shows no PSI above 0.2; the shifted set shows significant drift on `distance_km` and weather. Note how KS p-values flag even tiny shifts on large samples while PSI measures their size.

**Retraining rule.** Any model feature with PSI > 0.2 for two consecutive weekly windows, or a weekly ETA RMSE more than 15% above the release value, triggers a retrain on the latest 16 weeks of data, which must pass all release gates before it replaces the current model. PSI between 0.1 and 0.2 opens an investigation ticket but does not retrain automatically.

## 6. Responsible AI

### (i) Fairness of cancel-risk flags by city (test set, threshold 0.60)

| city | orders | positives | selection rate | TPR | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1622 | 0.4545 | 0.1423 | 0.1786 |
| Delhi | 450 | 25 | 0.1356 | 0.6000 | 0.1082 | 0.2459 |
| Hyderabad | 426 | 29 | 0.1690 | 0.6552 | 0.1335 | 0.2639 |
| Mumbai | 525 | 29 | 0.1752 | 0.6552 | 0.1472 | 0.2065 |
| Pune | 473 | 41 | 0.1564 | 0.4878 | 0.1250 | 0.2703 |

- Demographic parity difference (max − min selection rate) = **0.0397**
- Equal-opportunity difference (max − min TPR) = **0.2006**
- Selection ratio (min / max selection rate) = **0.7736** → **below 0.80: flagged**.

Interpretation: each city has only 25–41 cancellations in the test set, so a TPR difference of this size can come from a handful of orders; the gaps should be re-measured on more data before acting. City enters the model as a one-hot input, but the SHAP ranking in Part B is dominated by rider load, distance, basket value, cash-on-delivery and promo use, so the gaps mostly reflect each city's order mix rather than the city label. Mitigation: per-city thresholds chosen so that each city's TPR matches the overall TPR (equal opportunity); trade-off: total cost rises slightly and different customers face different cut-offs, which must be documented and justified.

### (ii) Privacy

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | uniquely identifies a transaction and links to one person |
| orders.csv | customer_id | direct identifier | persistent customer key |
| orders.csv | restaurant_id | quasi-identifier | with time and city narrows down a customer |
| orders.csv | order_ts | quasi-identifier | exact time of activity; habits reveal identity |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items | non-identifying | operational or business attribute; not about a person |
| orders.csv | order_value_inr | quasi-identifier | unusual values single people out |
| orders.csv | distance_km | quasi-identifier | with restaurant_id approximates the home address |
| orders.csv | prep_time_min | non-identifying | operational or business attribute; not about a person |
| orders.csv | rider_load | non-identifying | operational or business attribute; not about a person |
| orders.csv | weather | non-identifying | operational or business attribute; not about a person |
| orders.csv | payment_mode | quasi-identifier | behavioural attribute; combinable |
| orders.csv | promo_used | non-identifying | operational or business attribute; not about a person |
| orders.csv | delivery_time_min | non-identifying | operational or business attribute; not about a person |
| orders.csv | cancelled | non-identifying | operational or business attribute; not about a person |
| orders.csv | refund_issued | non-identifying | operational or business attribute; not about a person |
| restaurants.csv | restaurant_id | non-identifying | business, not a person |
| restaurants.csv | cuisine | non-identifying | operational or business attribute; not about a person |
| restaurants.csv | rating | non-identifying | operational or business attribute; not about a person |
| restaurants.csv | avg_prep_min | non-identifying | operational or business attribute; not about a person |
| restaurants.csv | price_tier | non-identifying | operational or business attribute; not about a person |
| customers.csv | customer_id | direct identifier | persistent customer key |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile |
| customers.csv | avg_order_value_inr | quasi-identifier | spending profile |
| customers.csv | promo_share | quasi-identifier | behavioural profile |
| customers.csv | late_night_share | quasi-identifier | behavioural profile |
| anomaly_truth.csv | order_id | direct identifier | order key |
| interactions.csv | user_id | direct identifier | persistent panel user key |
| interactions.csv | restaurant_id | quasi-identifier | taste profile across ratings |
| interactions.csv | rating | quasi-identifier | the rating vector is a fingerprint in sparse data |
| tickets.csv | ticket_id | direct identifier | ticket key linkable to an account |
| tickets.csv | text | quasi-identifier | free text can contain names, phones, addresses |
| tickets.csv | category | non-identifying | operational or business attribute; not about a person |
| help_center.json | doc_id | non-identifying | operational or business attribute; not about a person |
| help_center.json | text | non-identifying | operational or business attribute; not about a person |
| golden_set.json | question | non-identifying | operational or business attribute; not about a person |
| golden_set.json | expected_doc_id | non-identifying | operational or business attribute; not about a person |

Pseudonymisation replaces identifiers with a consistent token (e.g. a keyed hash) so records can still be linked by whoever holds the key; anonymisation removes or transforms data irreversibly so no one can re-identify a person. **Decision:** prediction logs store **no identifiers at all** — only endpoint, model version, prediction, confidence, latency and timestamp. Monitoring, drift and latency analysis do not need to know who ordered; if order-level debugging is ever required, a pseudonymised order token (HMAC with a rotated secret kept outside the log store) would be added, never the raw customer_id, phone or address.

### (iii) Documentation

`docs/model_card_eta.md`, `docs/model_card_cancel_risk.md` (generated by this script with the metrics above) and `docs/decisions.md` (decision records and risk register).

### (iv) Human oversight

Band edges come from the Stage 2 cost sweep on training out-of-fold probabilities: 0.60 is the cost-optimal threshold with a confirmation costing INR 15; 0.85 is the optimum of the same sweep when the contact is a human call assumed to cost INR 60.

| band | probability range | action | orders per 1,000 (train OOF) | orders per 1,000 (test) | cancel rate in band (test) | contact cost INR per 1,000 orders (test) |
|---|---|---|---|---|---|---|
| low | p < 0.60 | no action | 847.51 | 839.88 | 0.03 | 0.00 |
| medium | 0.60 ≤ p < 0.85 | proactive confirmation message | 132.73 | 134.62 | 0.18 | 2019.23 |
| high | p ≥ 0.85 | human support call | 19.75 | 25.50 | 0.51 | 1530.10 |

Cost implication: only the medium and high bands generate contact costs; a missed cancellation costs INR 120, so the high band — where the cancel rate is highest — is where a human's time pays back.
