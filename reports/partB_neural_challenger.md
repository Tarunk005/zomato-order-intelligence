# Part B, Stage 3 — Neural-network challenger (PyTorch)

All numbers are printed by `scripts/partB_neural.py`.

## 17. Architecture

`src/nn_model.py::CancelMLP`: input 36 (the Stage 2 preprocessing output, dense) → Linear(64) → BatchNorm1d → ReLU → Linear(32) → BatchNorm1d → ReLU → Linear(1) logit (no batch-norm, no ReLU on the output). Linear layers use He (Kaiming normal) initialisation with zero biases.

| layer | formula | parameters |
|---|---|---|
| Linear in→64 | 36×64 + 64 | 2368 |
| BatchNorm 64 | 64 + 64 | 128 |
| Linear 64→32 | 64×32 + 32 | 2080 |
| BatchNorm 32 | 32 + 32 | 64 |
| Linear 32→1 | 32×1 + 1 | 33 |
| **total (formula)** |  | 4673 |
| **sum(p.numel())** |  | 4673 |

The two counts are asserted equal.

## 18–19. Loss, optimiser and training loop

`BCEWithLogitsLoss(pos_weight = 14.277)` (negatives / positives of the training part) and Adam (lr 1e-3). DataLoader with mini-batches of 256, shuffling on. Each batch: `zero_grad` → forward → loss → `backward` → `step`. Evaluation under `torch.no_grad()` with `model.eval()` (batch-norm uses running statistics). Validation = 20% of the training set, stratified, seed 42.

## 20. Scheduler, early stopping, checkpoint

`ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; early stopping with patience 8, cap 60 epochs. `lr` is read from `optimizer.param_groups[0]['lr']` at the end of each epoch, before the scheduler step.

| epoch | train_loss | val_pr_auc | lr | note |
|---|---|---|---|---|
| 1 | 1.30822 | 0.17368 | 0.00100 | best (saved) |
| 2 | 1.15845 | 0.23098 | 0.00100 | best (saved) |
| 3 | 1.10286 | 0.25214 | 0.00100 | best (saved) |
| 4 | 1.07198 | 0.27016 | 0.00100 | best (saved) |
| 5 | 1.03973 | 0.27879 | 0.00100 | best (saved) |
| 6 | 1.01643 | 0.28930 | 0.00100 | best (saved) |
| 7 | 0.99445 | 0.29001 | 0.00100 | best (saved) |
| 8 | 0.97261 | 0.29091 | 0.00100 | best (saved) |
| 9 | 0.95507 | 0.29282 | 0.00100 | best (saved) |
| 10 | 0.94266 | 0.29207 | 0.00100 | no improvement 1/8 |
| 11 | 0.93789 | 0.28543 | 0.00100 | no improvement 2/8 |
| 12 | 0.92220 | 0.28402 | 0.00100 | no improvement 3/8 |
| 13 | 0.90126 | 0.29370 | 0.00100 | best (saved) |
| 14 | 0.88926 | 0.28581 | 0.00100 | no improvement 1/8 |
| 15 | 0.87449 | 0.28648 | 0.00100 | no improvement 2/8 |
| 16 | 0.86936 | 0.28175 | 0.00100 | no improvement 3/8 |
| 17 | 0.84627 | 0.28244 | 0.00100 | no improvement 4/8 |
| 18 | 0.82937 | 0.27806 | 0.00050 | no improvement 5/8 |
| 19 | 0.82245 | 0.27660 | 0.00050 | no improvement 6/8 |
| 20 | 0.81682 | 0.27719 | 0.00050 | no improvement 7/8 |
| 21 | 0.80951 | 0.27338 | 0.00050 | no improvement 8/8 -> EARLY STOP |

Best epoch **13** (validation PR-AUC 0.2937); stopped at epoch 21. The learning-rate column halves after each 3-epoch plateau. Best weights saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, reloaded into a freshly constructed model: max |logit difference| on validation = 0.00e+00 (< 1e-6, asserted).

## 21. Comparison on the same test set

| model | threshold | threshold chosen on | PR-AUC | recall | precision | cost INR / 1000 orders |
|---|---|---|---|---|---|---|
| Stage 2 best: (e) XGB scale_pos_weight | 0.6000 | training out-of-fold (cost) | 0.3142 | 0.5605 | 0.2298 | 5311.4548 |
| MLP 64-32 (BN, He init) | 0.6300 | validation hold-out (cost) | 0.2574 | 0.5223 | 0.2169 | 5618.7291 |

**Recommendation (≤150 words).** Serve the **XGBoost**. On the same test orders it has PR-AUC 0.314 vs 0.257 and an operating cost of INR 5311 vs 5619 per 1,000 orders. The PR-AUC gap is larger than the Stage 2 fold SD (≈ 0.03), so on accuracy the network does not earn its place. Interpretability favours XGBoost: exact TreeSHAP explanations already exist and operations managers can read them per order, while the MLP would need slower approximate explainers. Operating cost also favours XGBoost: a single small file, no PyTorch runtime in the serving image, CPU inference in microseconds and no batch-norm train/eval pitfalls. Keep the MLP as a monitored challenger and revisit if richer inputs (text, sequences) arrive.
