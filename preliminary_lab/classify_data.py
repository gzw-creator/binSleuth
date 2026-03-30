import json
import numpy as np

input_path = "./pre_test.jsonl"
entries = []
tokens = []

with open(input_path, "r", encoding="utf-8") as f:
    for line in f:
        entry = json.loads(line)
        entries.append(entry)
        tokens.append(entry.get("token", 0))

difficulty_f1 = {"short": [], "medium": [], "long": []}
for entry in entries:
    t = entry.get("token", 0)
    if t < 1024:
        diff = "short"
    elif t >= 2048:
        diff = "long"
    else:
        diff = "medium"
    entry["difficulty"] = diff
    f1 = entry.get("F1")
    if f1 is not None:
        difficulty_f1[diff].append(f1)

for diff in ["short", "medium", "long"]:
    scores = difficulty_f1[diff]
    avg_f1 = sum(scores) / len(scores) if scores else 0
    print(f"{diff}: count={len(scores)}, avg_F1={avg_f1:.4f}")
