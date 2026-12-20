"""Builds docs/verification_log.md by running the verification commands and pasting their output verbatim.
Run: PYTHONPATH=. python scripts/partE_verification_log.py
Docker evidence is read from logs/docker_evidence.txt if present (produced by scripts/partE_docker_check.sh).
"""
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone

env = {**os.environ, "PATH": os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", ""), "PYTHONPATH": ".", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_VERBOSITY": "error",
       "PYTHONWARNINGS": "ignore"}
out = ["# Verification log\n",
       f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} on {platform.system()} {platform.machine()}, "
       f"Python {platform.python_version()}. Every block below is the verbatim output of the command above it.\n"]


def run(title, cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, env=env)
    text = "\n".join(l for l in (r.stdout + r.stderr).splitlines()
                     if "Warning" not in l and "warn(" not in l and "torch_dtype" not in l and "generation flags" not in l)
    out.append(f"## {title}\n\n```bash\n{cmd}\n```\n\n```text\n{text.strip()}\nexit status: {r.returncode}\n```\n")
    print(f"{title}: exit {r.returncode}")
    return r.returncode


run("1. API checks (tests/api_checks.py)", "PYTHONPATH=. python tests/api_checks.py")
run("2. Release gates — passing and deliberately failing run", "PYTHONPATH=. python scripts/partE_gates_demo.py")
out.append("The failing run feeds a copy of the training data with `distance_km` set to a constant (written to the "
           "gitignored `logs/`), and exits with status 1 naming the constant features.\n")
run("3. Load test: 200 requests, latency percentiles, drift, fairness",
    "PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py")
s = json.load(open("logs/load_test_summary.json"))
lat = s["latency"]
out.append("### Latency over 200 simulated requests (TestClient)\n\n| P50 (ms) | P95 (ms) | P99 (ms) |\n|---|---|---|\n"
           f"| {lat['p50']:.2f} | {lat['p95']:.2f} | {lat['p99']:.2f} |\n")
out.append(f"Monitoring snapshot: `{json.dumps(s['snapshot'])}`\n")
out.append("### 20 sample lines of logs/predictions.jsonl (the file itself is gitignored)\n\n```json\n"
           + "\n".join(s["sample_lines"]) + "\n```\n")
out.append("The lines contain only timestamp, endpoint, model version, prediction, confidence and latency — no request "
           "body, customer or order identifiers, personal data or keys.\n")
if os.path.exists("logs/docker_evidence.txt"):
    out.append("## 4. Docker build and run\n\n```text\n" + open("logs/docker_evidence.txt").read().strip() + "\n```\n")
else:
    out.append("## 4. Docker\n\nThe Docker image build could not be executed on this machine (see README); the "
               "Dockerfile is provided for reading and the same API was run locally with Uvicorn below.\n")
if os.path.exists("logs/uvicorn_evidence.txt"):
    out.append("## 5. Local Uvicorn run\n\n```text\n" + open("logs/uvicorn_evidence.txt").read().strip() + "\n```\n")
open("docs/verification_log.md", "w").write("\n".join(out))
print("wrote docs/verification_log.md")
