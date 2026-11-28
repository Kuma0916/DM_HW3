"""Inspect three fixed OGB test examples; OpenAlex titles are display-only.

Run after ogb_experiment.py: .venv/bin/python ogb_cases.py
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ROOT = Path(__file__).parent
DATA = ROOT / "data/ogb/citation-v2"
RESULTS = ROOT / "results"
CASE_ROWS = [(6053, "low-degree success"), (196, "medium-degree success"), (6050, "zero-degree failure")]


def main():
    result = json.loads((RESULTS / "ogb.json").read_text())
    by_row = {c["split_row"]: c for c in result["cases"]}
    graph = sp.load_npz(ROOT / "data/ogb/train_graph.npz").tocsr()
    csc = graph.tocsc()
    mapping = pd.read_csv(DATA / "mapping/nodeidx2paperid.csv.gz", usecols=["paper id"], dtype=np.int64)["paper id"].to_numpy()
    examples = []
    node_ids = set()
    for row, label in CASE_ROWS:
        c = dict(by_row[row])
        c["label"] = label
        c["bridges"] = []
        for seed in c["seeds"]:
            target_citers = csc.indices[csc.indptr[c["target"]]:csc.indptr[c["target"]+1]]
            seed_citers = csc.indices[csc.indptr[seed]:csc.indptr[seed+1]]
            shared = np.intersect1d(target_citers, seed_citers)
            c["bridges"].append({"seed": seed, "shared_citer_count": len(shared), "example_citer": int(shared[0]) if len(shared) else None})
            if len(shared):
                node_ids.add(int(shared[0]))
        node_ids.update([c["source"], c["target"], *c["seeds"]])
        examples.append(c)
    mags = {node: int(mapping[node]) for node in node_ids}
    titles = {}
    query = urllib.parse.urlencode({"filter": "ids.mag:"+"|".join(map(str, mags.values())), "select":"id,title,publication_year,ids", "per-page":len(mags)})
    request = urllib.request.Request("https://api.openalex.org/works?"+query, headers={"User-Agent":"NYCU-DM-HW3/1.0 (academic research)"})
    with urllib.request.urlopen(request,timeout=30) as response:
        works = json.load(response)["results"]
    for w in works:
        mag = w.get("ids",{}).get("mag")
        if mag:
            titles[int(mag)] = {"title":w["title"],"year":w["publication_year"],"openalex":w["id"]}
    for c in examples:
        nodes = [c["source"],c["target"],*c["seeds"]]
        nodes += [b["example_citer"] for b in c["bridges"] if b["example_citer"] is not None]
        c["paper_display"] = {str(node): {"mag":mags[node], **titles.get(mags[node],{})} for node in nodes}
    (RESULTS / "ogb_cases.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps(examples,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
