"""Part D task 1: zero-shot vs few-shot ticket triage on tickets.sample(100, random_state=42).
Run: PYTHONPATH=. python scripts/partD_triage.py      (about 10-20 minutes on CPU with the local model)
Writes experiments/partD_triage_results.json, read by scripts/partD_support_assistant.py for the report.
"""
import json
import re
import time

import pandas as pd

from app.assistant import LABELS, classify_ticket, read_prompt
from app.llm import backend_name

tickets = pd.read_csv("data/tickets.csv")
evalset = tickets.sample(100, random_state=42)
eval_texts = set(evalset.text)
few = read_prompt("prompts/triage_few_shot.txt")
examples = re.findall(r"^Ticket: (.+)\n\{\"category\": \"(\w+)\"\}", few, re.M)
assert len(examples) == 6 and sorted(c for _, c in examples) == sorted(LABELS), examples
for text, cat in examples:
    assert text in set(tickets.text), f"example not a real ticket text: {text}"
    assert text not in eval_texts, f"few-shot example leaks into evaluation sample: {text}"
print(f"few-shot examples: 6, one per category, all text-disjoint from the 100 evaluation tickets "
      f"({len(eval_texts)} distinct evaluation texts)")

results = {"backend": backend_name(), "ticket_ids": evalset.ticket_id.tolist(), "truth": evalset.category.tolist(),
           "examples": examples}
for name, path in [("zero_shot", "prompts/triage_zero_shot.txt"), ("few_shot", "prompts/triage_few_shot.txt")]:
    prompt = read_prompt(path)
    preds, raws, t0 = [], [], time.time()
    for n, text in enumerate(evalset.text, 1):
        lab, raw = classify_ticket(text, prompt)
        preds.append(lab); raws.append(raw)
        if n % 25 == 0:
            print(f"  {name}: {n}/100 ({time.time() - t0:.0f}s)")
    acc = sum(p == t for p, t in zip(preds, evalset.category)) / 100
    invalid = sum(p is None for p in preds) / 100
    print(f"{name}: accuracy {acc:.2f}, invalid-output rate {invalid:.2f}")
    results[name] = {"pred": preds, "raw": raws, "accuracy": acc, "invalid_rate": invalid}
json.dump(results, open("experiments/partD_triage_results.json", "w"), indent=1)
print("wrote experiments/partD_triage_results.json")
