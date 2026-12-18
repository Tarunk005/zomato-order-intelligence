"""Part B Stage 3: PyTorch MLP challenger to the Stage 2 model.
Run: PYTHONPATH=. python scripts/partB_neural.py   (after scripts/partB_cancel.py)
Uses the fitted preprocessing inside models/cancel_pipeline.joblib; early stopping and threshold use a stratified 20%
validation hold-out of the training set; the test set is used once for the comparison table.
"""
import json
import random

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import SEED, load_split
from src.nn_model import CancelMLP, param_count_formula
from src.reporting import md_table

random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
torch.set_num_threads(4)
FN_COST, FP_COST = 120, 15

train, test = load_split()
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
prep = cancel_pipe[:-1]                       # same fitted preprocessing as Stage 2

def dense(df):
    X = prep.transform(df)
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=np.float32)

tr_part, val_part = train_test_split(train, test_size=0.2, random_state=SEED, stratify=train.cancelled)
X_tr, X_val, X_te = dense(tr_part), dense(val_part), dense(test)
y_tr, y_val, y_te = (d.cancelled.values.astype(np.float32) for d in (tr_part, val_part, test))
n_in = X_tr.shape[1]

model = CancelMLP(n_in)
total, lin_p, bn_p = param_count_formula(n_in)
torch_count = sum(p.numel() for p in model.parameters())
assert total == torch_count
print(f"input features {n_in}; params by formula {lin_p} (linear) + {bn_p} (batch-norm) = {total}; torch count = {torch_count}")

pos_weight = torch.tensor((y_tr == 0).sum() / (y_tr == 1).sum())
loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)
g = torch.Generator().manual_seed(SEED)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)), batch_size=256, shuffle=True, generator=g)
Xv = torch.from_numpy(X_val)


def logits_of(m, X):
    m.eval()
    with torch.no_grad():
        return m(torch.as_tensor(X)).numpy()


best_auc, best_epoch, wait, rows = -1.0, 0, 0, []
for epoch in range(1, 61):
    model.train(); total_loss = 0.0
    for xb, yb in loader:
        opt.zero_grad()                 # 1. zero the gradients
        out = model(xb)                 # 2. forward pass
        loss = loss_fn(out, yb)         # 3. loss
        loss.backward()                 # 4. backward pass
        opt.step()                      # 5. optimiser step
        total_loss += loss.item() * len(xb)
    val_auc = average_precision_score(y_val, logits_of(model, Xv))
    lr_now = opt.param_groups[0]["lr"]
    sched.step(val_auc)
    improved = val_auc > best_auc
    if improved:
        best_auc, best_epoch, wait = val_auc, epoch, 0
        torch.save(model.state_dict(), "models/cancel_mlp.pt")
    else:
        wait += 1
    rows.append({"epoch": epoch, "train_loss": total_loss / len(X_tr), "val_pr_auc": val_auc, "lr": lr_now,
                 "note": "best (saved)" if improved else f"no improvement {wait}/8"})
    print(f"epoch {epoch:2d} loss {rows[-1]['train_loss']:.4f} val PR-AUC {val_auc:.4f} lr {lr_now:.2e} {rows[-1]['note']}")
    if wait >= 8:
        rows[-1]["note"] += " -> EARLY STOP"
        print(f"early stopping at epoch {epoch}; best epoch {best_epoch} (val PR-AUC {best_auc:.4f})")
        break

# reload check
fresh = CancelMLP(n_in)
fresh.load_state_dict(torch.load("models/cancel_mlp.pt"))
model.load_state_dict(torch.load("models/cancel_mlp.pt"))
diff = np.abs(logits_of(fresh, Xv) - logits_of(model, Xv)).max()
assert diff < 1e-6
print(f"checkpoint reload: max |logit difference| on validation = {diff:.2e}")


def cost(y, p, t):
    pr = p >= t
    return (FN_COST * ((~pr) & (y == 1)).sum() + FP_COST * (pr & (y == 0)).sum()) / len(y) * 1000


# threshold for the MLP: same rule as Stage 2 (lowest cost, 0.05..0.95), chosen on the VALIDATION hold-out
sig = lambda z: 1 / (1 + np.exp(-z))
p_val = sig(logits_of(fresh, X_val))
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
mlp_thr = float(grid[np.argmin([cost(y_val, p_val, t) for t in grid])])
p_mlp = sig(logits_of(fresh, X_te))
p_xgb = cancel_pipe.predict_proba(test)[:, 1]
xgb_thr = thr_info["threshold"]


def summary(name, p, t, how):
    pr = p >= t
    tp = int((pr & (y_te == 1)).sum()); fp = int((pr & (y_te == 0)).sum()); fn = int(((~pr) & (y_te == 1)).sum())
    return {"model": name, "threshold": t, "threshold chosen on": how, "PR-AUC": average_precision_score(y_te, p),
            "recall": tp / (tp + fn), "precision": tp / (tp + fp) if tp + fp else 0.0,
            "cost INR / 1000 orders": cost(y_te, p, t)}

cmp = pd.DataFrame([summary(f"Stage 2 best: {thr_info['model']}", p_xgb, xgb_thr, "training out-of-fold (cost)"),
                    summary("MLP 64-32 (BN, He init)", p_mlp, mlp_thr, "validation hold-out (cost)")])
print(cmp.round(4).to_string(index=False))

md = ["# Part B, Stage 3 — Neural-network challenger (PyTorch)\n",
      "All numbers are printed by `scripts/partB_neural.py`.\n",
      "## 17. Architecture\n",
      f"`src/nn_model.py::CancelMLP`: input {n_in} (the Stage 2 preprocessing output, dense) → Linear(64) → BatchNorm1d → ReLU → "
      "Linear(32) → BatchNorm1d → ReLU → Linear(1) logit (no batch-norm, no ReLU on the output). Linear layers use He "
      "(Kaiming normal) initialisation with zero biases.\n",
      md_table(pd.DataFrame([["Linear in→64", f"{n_in}×64 + 64", n_in * 64 + 64], ["BatchNorm 64", "64 + 64", 128],
                             ["Linear 64→32", "64×32 + 32", 64 * 32 + 32], ["BatchNorm 32", "32 + 32", 64],
                             ["Linear 32→1", "32×1 + 1", 33], ["**total (formula)**", "", total],
                             ["**sum(p.numel())**", "", torch_count]], columns=["layer", "formula", "parameters"])),
      "\nThe two counts are asserted equal.\n",
      "## 18–19. Loss, optimiser and training loop\n",
      f"`BCEWithLogitsLoss(pos_weight = {float(pos_weight):.3f})` (negatives / positives of the training part) and Adam "
      "(lr 1e-3). DataLoader with mini-batches of 256, shuffling on. Each batch: `zero_grad` → forward → loss → "
      "`backward` → `step`. Evaluation under `torch.no_grad()` with `model.eval()` (batch-norm uses running statistics). "
      "Validation = 20% of the training set, stratified, seed 42.\n",
      "## 20. Scheduler, early stopping, checkpoint\n",
      "`ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; early stopping with patience 8, cap 60 epochs. "
      "`lr` is read from `optimizer.param_groups[0]['lr']` at the end of each epoch, before the scheduler step.\n",
      md_table(pd.DataFrame(rows), 5),
      f"\nBest epoch **{best_epoch}** (validation PR-AUC {best_auc:.4f}); stopped at epoch {rows[-1]['epoch']}. The learning-rate "
      "column halves after each 3-epoch plateau. Best weights saved with `torch.save(model.state_dict(), 'models/cancel_mlp.pt')`, "
      f"reloaded into a freshly constructed model: max |logit difference| on validation = {diff:.2e} (< 1e-6, asserted).\n",
      "## 21. Comparison on the same test set\n",
      md_table(cmp, 4)]
xg, ml = cmp.iloc[0], cmp.iloc[1]
winner = "XGBoost" if xg["cost INR / 1000 orders"] <= ml["cost INR / 1000 orders"] else "MLP"
md.append(f"\n**Recommendation ({'≤'}150 words).** Serve the **{winner if winner == 'XGBoost' else 'MLP'}**"
          + (f". On the same test orders it has PR-AUC {xg['PR-AUC']:.3f} vs {ml['PR-AUC']:.3f} and an operating cost of "
             f"INR {xg['cost INR / 1000 orders']:.0f} vs {ml['cost INR / 1000 orders']:.0f} per 1,000 orders. "
             if winner == "XGBoost" else
             f": it costs INR {ml['cost INR / 1000 orders']:.0f} vs {xg['cost INR / 1000 orders']:.0f} per 1,000 orders "
             f"(PR-AUC {ml['PR-AUC']:.3f} vs {xg['PR-AUC']:.3f}). ")
          + ("The PR-AUC gap is within fold-to-fold noise (Stage 2 fold SD ≈ 0.03), so accuracy alone does not justify switching. "
             if abs(xg["PR-AUC"] - ml["PR-AUC"]) < 0.03 else
             "The PR-AUC gap is larger than the Stage 2 fold SD (≈ 0.03), so on accuracy the network does not earn its place. ")
          + "Interpretability favours XGBoost: exact TreeSHAP explanations already exist and operations "
          "managers can read them per order, while the MLP would need slower approximate explainers. Operating cost also "
          "favours XGBoost: a single small file, no PyTorch runtime in the serving image, CPU inference in microseconds and no "
          "batch-norm train/eval pitfalls. Keep the MLP as a monitored challenger and revisit if richer inputs "
          "(text, sequences) arrive.\n")
open("reports/partB_neural_challenger.md", "w").write("\n".join(md))
print("wrote reports/partB_neural_challenger.md")
