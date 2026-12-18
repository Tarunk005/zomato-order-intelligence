# Model card — Cancellation-risk model

- **Model:** `(e) XGB scale_pos_weight` pipeline, `models/cancel_pipeline.joblib` (SHA-256 `afaf4ccd861637d775df690efc0b40aad720b353a67d8cf96d75b7acf0f47d51`); threshold **0.60** from `models/cancel_threshold.json`, chosen on training out-of-fold probabilities to minimise 120·FN + 15·FP.
- **Intended use:** decide which new orders get a proactive confirmation (see the oversight bands in `reports/partE_serving_and_responsible_ai.md`). Not for refusing service, changing prices, or restricting payment options for individuals.
- **Training data:** `data/train.csv` (9,568 orders, 6.54% cancelled). Leak-free features only (no `refund_issued`, no `delivery_time_min`, no `prep_time_min`).

## Metrics (test set, 2,392 orders, 157 cancellations)

| metric | value |
|---|---|
| PR-AUC | 0.3142 (no-skill 0.0656) |
| recall @ 0.60 | 0.5605 |
| precision @ 0.60 | 0.2298 |
| expected cost (INR / 1,000 orders) | 5311.5 |

By city (selection rate / TPR / FPR / precision): see the fairness table in `reports/partE_serving_and_responsible_ai.md`; selection ratio 0.774.

## Limitations
- Positives are rare (~6.5%), so per-city metrics rest on ~20–40 cancellations each and are noisy.
- Precision is low by design (a false alarm is cheap); a flag is a reason to confirm, not a prediction that the customer will cancel.
- Cash on delivery is a strong driver; the association is not causal (Part A chi-square test).

## Ethical considerations
- Payment mode and basket value can proxy for income; flagged customers must never get a worse service, only a confirmation.
- Human review is required for the highest-risk band; customers can always proceed with their order.
- Re-check fairness and the threshold whenever costs or the city mix change.
