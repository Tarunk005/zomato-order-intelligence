# Verification log

Generated 2026-12-20 11:06 UTC on Darwin x86_64, Python 3.12.13. Every block below is the verbatim output of the command above it.

## 1. API checks (tests/api_checks.py)

```bash
PYTHONPATH=. python tests/api_checks.py
```

```text
GET / -> 200
GET /health -> 200
GET /info -> 200
GET /metrics -> 200
order_id | API eta | offline eta | |diff| | API p | offline p | |diff|
100376 | 49.984026 | 49.984026 | 0.0e+00 | 0.169032 | 0.169032 | 0.0e+00
105045 | 58.993290 | 58.993290 | 7.1e-15 | 0.638898 | 0.638898 | 0.0e+00
105272 | 57.347971 | 57.347971 | 0.0e+00 | 0.246860 | 0.246860 | 0.0e+00
104708 | 37.384130 | 37.384130 | 7.1e-15 | 0.012140 | 0.012140 | 0.0e+00
101619 | 58.058880 | 58.058880 | 0.0e+00 | 0.915157 | 0.915157 | 0.0e+00
API == offline pipelines within 1e-9 for 5 complete test rows: OK
invalid body (items=0) -> 422
invalid body (weather='snow') -> 422
/support/ask policy question -> 200, refused=False, sources=['ZPOL-RF-02', 'ZPOL-PY-01', 'ZPOL-RF-03'], answer='The money for your cancelled order will be returned within 5 to 7 working days.'
/support/ask injection -> 200, refused=True, guardrails={'harm': {'category': 'none', 'action': 'allow'}, 'injection': {'level1': True, 'level2': True, 'blocked': True}}
ALL API CHECKS PASSED
exit status: 0
```

## 2. Release gates — passing and deliberately failing run

```bash
PYTHONPATH=. python scripts/partE_gates_demo.py
```

```text
=== PASSING RUN: PYTHONPATH=. python mlops/pipeline_gates.py
[PASS] data gate {"minority_share": 0.0654, "n_features": 18, "n_encoded_columns": 36}
[PASS] model gate {"eta_rmse": 5.56, "baseline_rmse": 14.75, "cancel_pr_auc": 0.3142, "positive_rate": 0.0656}
[PASS] output gate {"labels": [0, 1], "eta_min": 21.987}
RESULT: ALL GATES PASSED
exit status: 0

=== FAILING RUN (distance_km constant): PYTHONPATH=. python mlops/pipeline_gates.py --train logs/train_constant_feature.csv
[FAIL] data gate {"minority_share": 0.0654, "n_features": 18, "n_encoded_columns": 36}
    reason: constant feature(s): ['distance_km', 'distance_band']
[PASS] model gate {"eta_rmse": 5.56, "baseline_rmse": 14.75, "cancel_pr_auc": 0.3142, "positive_rate": 0.0656}
[PASS] output gate {"labels": [0, 1], "eta_min": 21.987}
RESULT: RELEASE BLOCKED
exit status: 1
exit status: 0
```

The failing run feeds a copy of the training data with `distance_km` set to a constant (written to the gitignored `logs/`), and exits with status 1 naming the constant features.

## 3. Load test: 200 requests, latency percentiles, drift, fairness

```bash
PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
```

```text
200 requests: P50 28.84 ms, P95 33.28 ms, P99 42.30 ms; counter 200 predictions / 0 errors; gauge flagged share (last 100 cancel-risk) 0.14
shift: heavy_rain 184 -> 598 rows (414 relabelled of 2392)
                             feature  PSI bins    PSI   status
                               items         6 0.0007 no drift
                     order_value_inr        10 0.0017 no drift
                         distance_km        10 0.0031 no drift
                       prep_time_min        10 0.0030 no drift
                          rider_load         5 0.0009 no drift
                          promo_used         1 0.0000 no drift
weather (4 categories incl. missing)         4 0.0007 no drift
                             feature  PSI bins    PSI            status
                               items         6 0.0007          no drift
                     order_value_inr        10 0.0017          no drift
                         distance_km        10 4.8945 significant drift
                       prep_time_min        10 0.0030          no drift
                          rider_load         5 0.0009          no drift
                          promo_used         1 0.0000          no drift
weather (4 categories incl. missing)         4 0.2326 significant drift
     city  orders  positives  selection rate    TPR    FPR  precision
Bengaluru     518         33          0.1622 0.4545 0.1423     0.1786
    Delhi     450         25          0.1356 0.6000 0.1082     0.2459
Hyderabad     426         29          0.1690 0.6552 0.1335     0.2639
   Mumbai     525         29          0.1752 0.6552 0.1472     0.2065
     Pune     473         41          0.1564 0.4878 0.1250     0.2703
DPD 0.0397, EOD 0.2006, selection ratio 0.7736 (FLAG)
  band probability range                         action  orders per 1,000 (train OOF)  orders per 1,000 (test)  cancel rate in band (test)  contact cost INR per 1,000 orders (test)
   low          p < 0.60                      no action                        847.51                   839.88                        0.03                                      0.00
medium   0.60 ≤ p < 0.85 proactive confirmation message                        132.73                   134.62                        0.18                                   2019.23
  high          p ≥ 0.85             human support call                         19.75                    25.50                        0.51                                   1530.10
wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_eta.md, docs/model_card_cancel_risk.md
exit status: 0
```

### Latency over 200 simulated requests (TestClient)

| P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|
| 28.84 | 33.28 | 42.30 |

Monitoring snapshot: `{"total_predictions": 200, "total_errors": 0, "cancel_flagged_share_last_100": 0.14, "latency_ms": {"p50": 28.84150049794698, "p95": 33.27624751036637, "p99": 42.29520195993236}}`

### 20 sample lines of logs/predictions.jsonl (the file itself is gitignored)

```json
{"timestamp": "2026-12-20T11:07:54.751+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 51.212, "confidence": 5.3991, "latency_ms": 31.357}
{"timestamp": "2026-12-20T11:07:54.779+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.888, "latency_ms": 24.402}
{"timestamp": "2026-12-20T11:07:54.811+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 57.35, "confidence": 5.3991, "latency_ms": 29.285}
{"timestamp": "2026-12-20T11:07:54.845+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.6362, "latency_ms": 31.178}
{"timestamp": "2026-12-20T11:07:54.879+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 45.07, "confidence": 5.3991, "latency_ms": 30.455}
{"timestamp": "2026-12-20T11:07:54.913+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.929, "latency_ms": 31.368}
{"timestamp": "2026-12-20T11:07:54.946+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 37.275, "confidence": 5.3991, "latency_ms": 29.685}
{"timestamp": "2026-12-20T11:07:54.977+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.5121, "latency_ms": 28.215}
{"timestamp": "2026-12-20T11:07:55.016+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 48.366, "confidence": 5.3991, "latency_ms": 34.323}
{"timestamp": "2026-12-20T11:07:55.048+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.9441, "latency_ms": 29.192}
{"timestamp": "2026-12-20T11:07:55.079+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 59.879, "confidence": 5.3991, "latency_ms": 28.221}
{"timestamp": "2026-12-20T11:07:55.111+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.5889, "latency_ms": 29.736}
{"timestamp": "2026-12-20T11:07:55.146+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 81.632, "confidence": 5.3991, "latency_ms": 31.17}
{"timestamp": "2026-12-20T11:07:55.177+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 1, "confidence": 0.6605, "latency_ms": 28.065}
{"timestamp": "2026-12-20T11:07:55.212+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 63.283, "confidence": 5.3991, "latency_ms": 32.785}
{"timestamp": "2026-12-20T11:07:55.244+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.5667, "latency_ms": 28.785}
{"timestamp": "2026-12-20T11:07:55.275+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 59.643, "confidence": 5.3991, "latency_ms": 28.333}
{"timestamp": "2026-12-20T11:07:55.306+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.7156, "latency_ms": 27.931}
{"timestamp": "2026-12-20T11:07:55.338+00:00", "endpoint": "/predict/eta", "model_version": "eta-7476a9f3a663", "prediction": 36.392, "confidence": 5.3991, "latency_ms": 28.555}
{"timestamp": "2026-12-20T11:07:55.369+00:00", "endpoint": "/predict/cancel-risk", "model_version": "cancel-afaf4ccd8616", "prediction": 0, "confidence": 0.5159, "latency_ms": 28.151}
```

The lines contain only timestamp, endpoint, model version, prediction, confidence and latency — no request body, customer or order identifiers, personal data or keys.

## 4. Docker build and run

```text
$ docker build -t order-intel-api .
#15 [11/11] COPY data/restaurants.csv data/help_center.json data/
#15 DONE 0.0s

#16 exporting to image
#16 exporting layers
#16 exporting layers 136.0s done
#16 exporting manifest sha256:b4124484520515aa29696f2bbc220118d05099958772175ab34705334f73b548 0.0s done
#16 exporting config sha256:5e8f47e329096fbf50985abbfeef88a03b7a4b9b79b33705310e7fd73c55229b 0.0s done
#16 exporting attestation manifest sha256:fcb075eeecd9b47ab3639f91410a5719a97abfc87e96e31471fd4ea558035a42 0.0s done
#16 exporting manifest list sha256:2bbcc079b8e5c059a9b65103b00fc1947094ea5d84c17ad656a63f1acbe00455 0.0s done
#16 naming to docker.io/library/order-intel-api:latest
#16 naming to docker.io/library/order-intel-api:latest 0.0s done
#16 unpacking to docker.io/library/order-intel-api:latest
#16 unpacking to docker.io/library/order-intel-api:latest 40.7s done
#16 DONE 177.0s
build exit status: 0
$ docker run -d --rm -p 8000:8000 --name order-intel order-intel-api
5ae494bf0df25358f3d991dbd2f30b8a2d696024de4ee8e4bd687197385031c4
$ curl -s http://localhost:8000/health
{"status":"ok"}
$ docker image ls order-intel-api
IMAGE                    ID             DISK USAGE   CONTENT SIZE   EXTRA
order-intel-api:latest   2bbcc079b8e5       3.73GB         1.01GB   U    
$ docker logs order-intel | tail -n 5
INFO:     Started server process [1]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
INFO:     192.168.65.1:52355 - "GET /health HTTP/1.1" 200 OK
```

## 6. Fresh-clone reproduction run (20 December 2026)

The repository was cloned into an empty folder and the whole pipeline was rerun with `bash scripts/run_all.sh`. Key lines of its output, verbatim:

```text
=== data
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
=== Part A
cleaned row count: 11960
=== Part B1
FINAL test RMSE=5.560 MAE=4.150 R2=0.8579; improvement vs baseline 62.3% (meets the 30% target); 13 rows logged
=== Part B2
best by mean CV PR-AUC: (e) XGB scale_pos_weight (gap to 2nd 0.0004; near-tie=True)
cost-optimal threshold on training OOF = 0.60 (OOF cost 5722.2 INR/1000)
=== Part B3
early stopping at epoch 21; best epoch 13 (val PR-AUC 0.2937)
=== Part C
chosen K = 3
sparsity 0.9179; test RMSE global-mean 1.1751, item-based 1.0055
=== Part D index
=== Part D triage
zero_shot: accuracy 0.59, invalid-output rate 0.00
few_shot: accuracy 0.97, invalid-output rate 0.00
=== Part D assistant (includes the human-vs-judge check)
best retriever: rerank
chosen threshold: 0.25
human vs judge on 8 answers: mean absolute difference 2.50, within one point 0%
=== guardrail tests
ALL GUARDRAIL CHECKS PASSED
=== Part E verification log (API checks, gates, load test, drift, fairness)
```

Comparing the clone with the committed files: data, models and the Part A–D reports were byte-identical; only latency timings and a random-forest CV standard deviation in the 16th decimal place differed.
