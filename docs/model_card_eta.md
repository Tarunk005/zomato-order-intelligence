# Model card — ETA (delivery-time) model

- **Model:** `Lasso` pipeline, `models/eta_pipeline.joblib` (SHA-256 `7476a9f3a6630f7d419e43aa581736f3c42823477b445181ac7d586b44d144de`). First step: `build_features` with training-set restaurant frequency counts.
- **Intended use:** the delivery-time estimate shown to a customer when an order is placed, for orders in the five launch cities. Not for rider pay, penalties or performance management of riders or restaurants.
- **Training data:** `data/train.csv` — 9,568 cleaned synthetic orders (Jan–Apr 2026), SHA-256 `00e17bb4d25310fa…`. Inputs: distance, rider load, items, basket value, promo, restaurant attributes (rating, avg prep time, price tier, cuisine), hour (sin/cos, peak flag), weather, city, payment mode, restaurant frequency. `prep_time_min` is excluded (not known when the estimate is shown).

## Metrics (test set, 2,392 orders)

| metric | value |
|---|---|
| RMSE (min) | 5.560 |
| MAE (min) | 4.150 |
| R² | 0.8579 |
| baseline RMSE (train mean) | 14.750 |

By city (RMSE, min): Bengaluru 5.34, Delhi 5.43, Hyderabad 5.39, Mumbai 5.38, Pune 6.22.
By weather (RMSE, min): clear 5.60, heavy_rain 5.08, missing 5.96, rain 5.54.
Distance bands and the distance-missing segment: see `reports/partB_eta_model.md` §7.

## Limitations
- Error grows with distance; orders with a missing distance are by far the least reliable (median-imputed distance).
- Synthetic, four-month data: no festivals, monsoon season, road closures or live traffic.
- Assumes the rider-load value is available at order time; if dispatch happens later, the estimate should be refreshed.

## Ethical considerations
- An optimistic ETA shifts frustration onto riders; present long-distance estimates as a range.
- Do not use ETA residuals to rate individual riders — the model does not see traffic or restaurant hand-over delays.
- Monitor RMSE by city monthly so no city systematically receives worse estimates.
