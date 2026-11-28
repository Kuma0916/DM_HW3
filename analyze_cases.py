"""Inspect the training articles supporting selected test-set co-citations."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
data = ROOT / "data"
pilot = json.loads((ROOT / "results/pilot.json").read_text(encoding="utf-8"))
train = [paper for year in (2021, 2022)
         for paper in json.loads((data / f"articles_{year}.json").read_text(encoding="utf-8"))]
cases = pilot["cases"]
selected = [
    ("Predicting Group Choices from Group Profiles", "In pursuit of satisfaction and the prevention of embarrassment"),
    ("VisCARS: Knowledge Graph-Based Context-Aware Recommender System", "Progress in context-aware recommender systems"),
    ("A graph neural network with topic relation heterogeneous", "Factorizing personalized Markov chains"),
]
metadata = {}
for line in (data / "candidate_metadata.jsonl").read_text(encoding="utf-8").splitlines():
    item = json.loads(line)
    metadata[item["display_name"]] = item["id"]

for paper_prefix, target_prefix in selected:
    case = next(case for case in cases if case["paper"].startswith(paper_prefix)
                and case["target"].startswith(target_prefix))
    print("\nPAPER:", case["paper"])
    print("TARGET:", case["target"])
    print("RANKS:", case["ranks"])
    print("SEEDS:", case["seeds"])
    for seed in case["seeds"]:
        seed_id = metadata[seed]
        bridges = [paper["display_name"] for paper in train
                   if case["target_id"] in (paper.get("referenced_works") or [])
                   and seed_id in (paper.get("referenced_works") or [])]
        print("  CO-CITED WITH:", seed, "count=", len(bridges), "examples=", bridges[:2])
