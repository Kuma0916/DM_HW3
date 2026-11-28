"""Report slice-level uncertainty without rerunning the held-out test model."""

import json
import math
import random
from pathlib import Path


path = Path(__file__).resolve().parent / "results/pilot.json"
result = json.loads(path.read_text(encoding="utf-8"))
cases = result["cases"]


def ndcg(rank):
    return 1 / math.log2(rank + 1) if rank <= 10 else 0


for label, subset in (("tail<=2", [x for x in cases if x["train_citations"] <= 2]),
                      ("non-tail>2", [x for x in cases if x["train_citations"] > 2])):
    gains = [ndcg(x["ranks"]["Text + co-citation"]) - ndcg(x["ranks"]["Text TF-IDF"])
             for x in subset]
    boot = []
    rng = random.Random(20261127)
    for _ in range(1000):
        boot.append(sum(gains[rng.randrange(len(gains))] for _ in gains) / len(gains))
    boot.sort()
    print(label, "n=", len(gains), "mean gain=", round(sum(gains) / len(gains), 4),
          "95% CI=", [round(boot[24], 4), round(boot[975], 4)])

print("improved ranks:", sum(x["ranks"]["Text + co-citation"] < x["ranks"]["Text TF-IDF"] for x in cases))
print("worsened ranks:", sum(x["ranks"]["Text + co-citation"] > x["ranks"]["Text TF-IDF"] for x in cases))
