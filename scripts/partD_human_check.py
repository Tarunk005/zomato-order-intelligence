"""Part D task 5 (last step): compare 8 human accuracy grades with the judge's scores.
Run: PYTHONPATH=. python scripts/partD_human_check.py   (fast; reads experiments/partD_answers.json)
Fills the "Human grades vs judge" section of reports/partD_support_assistant.md.
"""
import json
import re

import pandas as pd

from src.reporting import md_table

answers = json.load(open("experiments/partD_answers.json"))
hg = json.load(open("data/human_grades.json"))
rows = []
for h in hg["grades"]:
    a = answers[h["q"] - 1]
    j = a["judge"]["accuracy"]["score"]
    rows.append({"#": h["q"], "expected": a["expected"], "answer (start)": a["answer"].replace("\n", " ")[:110],
                 "human accuracy": h["accuracy"], "judge accuracy": j, "abs diff": abs(h["accuracy"] - j)})
df = pd.DataFrame(rows)
mad, within = df["abs diff"].mean(), (df["abs diff"] <= 1).mean()
print(f"human vs judge on {len(df)} answers: mean absolute difference {mad:.2f}, within one point {within:.0%}")
section = (f"Grader: {hg['grader']}. Rubric: {hg['rubric']}.\n\n" + md_table(df) +
           f"\n\nMean absolute difference = **{mad:.2f}**; share within one point = **{within:.0%}**. "
           f"Mean accuracy: human **{df['human accuracy'].mean():.2f}**, judge **{df['judge accuracy'].mean():.2f}**. "
           f"Judge higher than human on {(df['judge accuracy'] > df['human accuracy']).sum()} answers, lower on "
           f"{(df['judge accuracy'] < df['human accuracy']).sum()}, equal on {(df['abs diff'] == 0).sum()}.\n")
notes = [f"- **Q{h['q']}:** {h['note']}" for h in hg["grades"] if h.get("note")]
if notes:
    section += "\nGrader's notes on the largest disagreements:\n\n" + "\n".join(notes) + "\n"
if hg.get("conclusion"):
    section += f"\nWould I trust the judge on its own? {hg['conclusion']}\n"
path = "reports/partD_support_assistant.md"
txt = open(path).read()
txt = re.sub(r"(### Human grades vs judge \(8 answers\)\n\n?)(.*)\Z", lambda m: m.group(1) + section, txt, flags=re.S)
open(path, "w").write(txt)
print(f"updated {path}")
