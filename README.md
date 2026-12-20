# Order Intelligence Platform — delivery time, cancellation risk and support assistant

A reproducible, production-minded system for a fictional food-delivery platform, built in one repository: an audited order
dataset, a delivery-time (ETA) regression model, a cost-aware cancellation-risk classifier with a neural challenger,
customer segmentation / anomaly detection / a restaurant recommender, a retrieval-augmented support assistant with
guardrails, and a FastAPI service with release gates, monitoring, drift checks and responsible-AI documentation.
All data is synthetic (`data/generate_data.py`, seed 2026); no real company data, policy or system is involved.

## Stack and free-path choices

| dependency | choice made here |
|---|---|
| Python | 3.12 (venv created with `uv venv --python 3.12`) on an **Intel Mac (x86_64)** |
| library stack | the Intel-Mac combination from the brief: numpy 1.26.4, pandas 2.3.3, torch 2.2.2 (CPU), transformers 4.57.6, sentence-transformers 5.7.0, shap 0.49.1, xgboost 3.0.5 — all pinned in `requirements.txt` |
| OpenMP for XGBoost | Homebrew's `libomp` could not be installed on this machine, so `libxgboost.dylib` was pointed at the `libomp.dylib` that scikit-learn's wheel already bundles: `install_name_tool -add_rpath "@loader_path/../../sklearn/.dylibs" .venv/lib/python3.12/site-packages/xgboost/lib/libxgboost.dylib`. On Linux/Docker nothing is needed (the wheel bundles OpenMP). |
| language model (triage, answers, judge, level-2 injection check) | **local Qwen/Qwen2.5-0.5B-Instruct** via transformers on CPU, greedy decoding. A deterministic stub with the same signatures exists (`ZOMATO_LLM=stub`) and is what the Docker image uses. |
| embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384-d, normalised) |
| cross-encoder re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| vector store | ChromaDB, in-process, persisted to `chroma_store/` (gitignored, rebuilt by `scripts/partD_build_index.py`) |
| BM25 | own implementation in `app/retrieval.py` with the `[a-z0-9]+` tokenizer |
| Docker | Docker Desktop; build/run evidence in `docs/verification_log.md` |

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/        generate_data.py + generated files; train/test(.csv, _imputed.csv) from Part A; oos_questions.json; human_grades.json
src/         cleaning.py, features.py (build_features + pipelines), reporting.py, nn_model.py, recommender.py, text_split.py
scripts/     run_all.sh, partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py, partC_customer_intelligence.py,
             partD_build_index.py, partD_triage.py, partD_support_assistant.py, partE_serving_and_responsible_ai.py,
             partE_gates_demo.py, partE_verification_log.py, partE_docker_check.sh, partD_human_check.py
reports/     partA_data_audit.md, partB_eta_model.md, partB_cancel_risk.md, partB_neural_challenger.md,
             partC_customer_intelligence.md, partD_support_assistant.md, partE_serving_and_responsible_ai.md
experiments/ experiment_log.csv (+ partD_triage_results.json, partD_answers.json)
models/      eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, eta_meta.json,
             support_config.json, cancel_oof_best.npy
prompts/     triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/         main.py (FastAPI), llm.py, retrieval.py, assistant.py
guardrails/  input_guard.py, output_guard.py
mlops/       pipeline_gates.py, monitoring.py, drift.py
tests/       api_checks.py, guardrail_checks.py
docs/        verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
logs/        predictions.jsonl (gitignored)      chroma_store/ (gitignored)
```

## Data dictionary

### orders.csv (raw, deliberately dirty — 12,400 rows)

| column | meaning |
|---|---|
| order_id | order identifier |
| customer_id | joins to customers.csv |
| restaurant_id | joins to restaurants.csv |
| order_ts | order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | customer city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items in the basket |
| order_value_inr | basket value in Indian Rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance (some missing, 15 set to −1) |
| prep_time_min | realised kitchen preparation time (some missing) |
| rider_load | orders already assigned to the rider (some missing) |
| weather | clear, rain, heavy_rain, or the text `NA` |
| payment_mode | upi, card, cod, wallet |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaks the target) |

### Other files

| file | contents |
|---|---|
| restaurants.csv | 240 restaurants: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1–3) |
| customers.csv | 1,800 customers: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden segments; Part C) |
| interactions.csv | separate rating panel: user_id (not customers.csv's id), restaurant_id (1–80), rating 1–5; 19,694 rows |
| tickets.csv | 600 support tickets: ticket_id, text, category (six classes) |
| help_center.json | 18 policy documents: doc_id, text |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket; only used to score Part C detectors |
| train.csv / test.csv | Part A cleaned 80/20 split (stratified on cancelled, seed 42) with `is_value_outlier`; missing values kept |
| train_imputed.csv / test_imputed.csv | the same with train-only medians / mode imputed |
| oos_questions.json | 8 out-of-scope questions (4 near-domain, 4 far-domain) for the Part D guardrail |
| human_grades.json | 8 human accuracy grades used to check the Part D judge |

## Reproduce everything (from the repository root, in order)

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
pip install -r requirements.txt
```

| # | command | one-line result |
|---|---|---|
| 1 | `python data/generate_data.py` | orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400; cancel rate 0.0653 |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | cleaned row count: 11960; train 9568 / test 2392; NumPy vs pandas max diff 1.4e-14 |
| 3 | `PYTHONPATH=. python scripts/partB_eta.py` | FINAL Lasso test RMSE=5.560 (baseline 14.750, -62.3%, meets 30% target) |
| 4 | `PYTHONPATH=. python scripts/partB_cancel.py` | best (e) XGB scale_pos_weight, CV PR-AUC 0.2607; threshold 0.60; test PR-AUC 0.3142 |
| 5 | `PYTHONPATH=. python scripts/partB_neural.py` | params 4673 = 4673; early stop epoch 21 (best 13); MLP test PR-AUC 0.2574 |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | K = 3; z-score F1 1.00; item-CF RMSE 1.0055 vs global 1.1751; user 1 -> 71, 58, 56, 46, 6 |
| 7 | `PYTHONPATH=. python scripts/partD_build_index.py` | dim 384; collection count = 18, space = cosine |
| 8 | `PYTHONPATH=. python scripts/partD_triage.py` | zero_shot accuracy 0.59, few_shot accuracy 0.97, invalid 0.00 (~40 min on CPU) |
| 9 | `PYTHONPATH=. python scripts/partD_support_assistant.py` | best retriever rerank (MRR 0.8631); threshold 0.25; human vs judge MAD 1.38 (~15 min) |
| 10 | `PYTHONPATH=. python tests/api_checks.py` | ALL API CHECKS PASSED |
| 11 | `PYTHONPATH=. python scripts/partE_gates_demo.py` | ALL GATES PASSED (exit 0) / RELEASE BLOCKED constant feature (exit 1) |
| 12 | `PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py` | 200 requests P50/P95/P99 ms; shifted distance_km PSI 4.89; selection ratio 0.77 (flag) |
| 13 | `bash scripts/partE_docker_check.sh` | build exit status: 0; /health -> {"status":"ok"} |
| 14 | `PYTHONPATH=. python scripts/partE_verification_log.py` | wrote docs/verification_log.md |

On an Intel Mac, also run the `install_name_tool` line from the stack table after installing. Steps 8–9 need the local model (about 1 GB, downloaded once from the Hugging Face hub); set `ZOMATO_LLM=stub` to use the deterministic stub instead.

## Run the API

```bash
PYTHONPATH=. python scripts/partD_build_index.py
```

```bash
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
```

```bash
curl -s -X POST localhost:8000/predict/eta -H 'Content-Type: application/json' -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 640, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "cod", "promo_used": 0}'
```

Interactive docs at `/docs`. Endpoints: `GET /`, `/health`, `/info`, `/metrics`; `POST /predict/eta`,
`/predict/cancel-risk`, `/support/ask` (body `{"question": "..."}`). With Docker:

```bash
docker build -t order-intel-api . && docker run --rm -p 8000:8000 order-intel-api
```

Inside the container the assistant runs with the stub and without the Chroma store, so `/support/ask` returns the
refusal string with `refused: true` (documented in the verification log); the two prediction endpoints are complete.

One command runs the whole sequence above (except Docker):

```bash
bash scripts/run_all.sh
```

## Known limitations

- **Small local model.** Qwen2.5-0.5B answers short policy questions well when retrieval is right, but it cannot be trusted
  as a judge (mean absolute difference of 1.38 points from the human grades, up to 4 points on one answer) or as a stand-alone injection classifier; level 2
  of the input guard therefore ORs the model verdict with an intent-pattern heuristic (details in the Part D report).
- **Synthetic data.** All findings describe the generator's world (four months, five cities), not a real platform.
- **Per-city fairness numbers** rest on 25–41 cancellations per city in the test set and are noisy.
- **Docker image** runs the assistant with the stub and no Chroma store, so `/support/ask` refuses inside the container.

## Security note

Model files are pickles: never load a `.joblib` / `.pt` file from an untrusted source. The SHA-256 of each saved model is
recorded in its report.
