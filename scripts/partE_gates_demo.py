"""Part E task 3: one passing and one deliberately failing run of the release gates.
Run: PYTHONPATH=. python scripts/partE_gates_demo.py
The failing copy (distance_km made constant) is written to logs/ (gitignored), never to data/.
"""
import os
import subprocess
import sys

import pandas as pd

os.makedirs("logs", exist_ok=True)
broken = pd.read_csv("data/train.csv")
broken["distance_km"] = 5.0
broken.to_csv("logs/train_constant_feature.csv", index=False)
env = {**os.environ, "PYTHONPATH": "."}
for label, args in [("PASSING RUN", []), ("FAILING RUN (distance_km constant)", ["--train", "logs/train_constant_feature.csv"])]:
    cmd = [sys.executable, "mlops/pipeline_gates.py", *args]
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    print(f"=== {label}: PYTHONPATH=. python mlops/pipeline_gates.py {' '.join(args)}".rstrip())
    print(r.stdout.strip())
    print(f"exit status: {r.returncode}\n")
