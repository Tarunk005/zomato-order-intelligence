# Decision records and risk register

## DR-1 — Exclude `prep_time_min`, keep `rider_load`

- **Context:** both columns describe the kitchen and the rider, but they become known at different moments. The ETA and the cancellation risk are computed when the order is placed.
- **Decision:** `prep_time_min` (the realised kitchen time, measured at hand-over) is excluded from every model; the restaurant's historical `avg_prep_min` replaces it. `rider_load` (the candidate rider's current queue, known to the dispatcher at order time) is kept. The API request schema follows this list.
- **Consequence:** ETA error is a little higher than with the leaky column (about 2–3 min of kitchen noise cannot be explained), but offline numbers match what serving can achieve. If dispatch moves to after order placement, `rider_load` must be re-evaluated.

## DR-2 — One feature function inside every pipeline

- **Context:** training-serving skew is a common production failure: features recomputed differently in the API, or frequency counts recomputed from live traffic.
- **Decision:** `src/features.py::build_features` is the first pipeline step (`FunctionTransformer(build_features, kw_args={"freq_counts": ...})`) of both saved models, with the training-set restaurant counts frozen inside it. The API passes raw request fields straight into the pipeline.
- **Consequence:** `tests/api_checks.py` shows API and offline predictions equal to 1e-9. The cost is that `data/restaurants.csv` must ship with the service (it is copied into the Docker image).

## DR-3 — Cancellation threshold chosen by business cost, not 0.5

- **Context:** a missed cancellation costs INR 120, a confirmation INR 15; positives are ~6.5%.
- **Decision:** sweep 0.05–0.95 on training out-of-fold probabilities and pick the minimum expected cost; store it in `models/cancel_threshold.json`; never tune it on the test set.
- **Consequence:** more false alarms than at 0.5 for XGBoost-with-weights calibrations, but lower total cost; the threshold must be re-derived whenever the cost assumptions change.

## DR-4 — Serve XGBoost, keep the MLP as a challenger

- **Context:** Stage 3 compared a PyTorch MLP to the Stage 2 winner on the same test orders.
- **Decision:** serve the XGBoost pipeline (better PR-AUC and cost, exact TreeSHAP explanations, no PyTorch at serving time).
- **Consequence:** smaller image and simpler operations; the MLP checkpoint stays in `models/cancel_mlp.pt` for future comparison.

## DR-5 — Local 0.5 B model and a similarity-threshold refusal for the assistant

- **Context:** no paid API is allowed; a small local model hallucinates easily.
- **Decision:** Qwen2.5-0.5B-Instruct on CPU with greedy decoding, grounded prompt, refusal when the top dense similarity is below the threshold chosen in Part D, input and output guardrails around it. A deterministic stub is available (`ZOMATO_LLM=stub`) and is what the Docker image uses.
- **Consequence:** answers are short and sometimes imprecise; every answer is traceable to retrieved policy ids, and out-of-scope questions are refused without generation.

## Risk register

| # | risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|---|
| R1 | Input drift (new city, monsoon, longer trips) degrades ETA | medium | high | weekly PSI/KS (`mlops/drift.py`), retraining rule in Part E report | ML engineer |
| R2 | Cancel-risk flags fall unevenly on some cities or payment groups | medium | medium | per-city fairness table each release; selection-ratio alert < 0.80; flags only trigger confirmations, never refusals | ML + ops lead |
| R3 | Prompt injection or data exfiltration through the assistant | medium | high | two-level input guard, similarity refusal, output PII masking and link allow-list | ML engineer |
| R4 | Assistant states a wrong policy | medium | medium | grounded prompt with cited ids, judge + human spot checks, refusal below threshold | support lead |
| R5 | Malicious or corrupted model file loaded | low | high | load only files whose SHA-256 matches the reports; never load pickles from untrusted sources | ML engineer |
| R6 | Personal data leaks into logs | low | high | log schema without request bodies or identifiers, asserted in `scripts/partE_serving_and_responsible_ai.py` | ML engineer |
