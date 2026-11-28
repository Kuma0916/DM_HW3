"""Frozen OGB citation2 comparison on a preregistered query subset.

Run: .venv/bin/python ogb_experiment.py
The official zip is downloaded separately; see README.md. Test is scored once
after validation has selected the two graph fusion weights.
"""

from __future__ import annotations

import gzip
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ROOT = Path(__file__).parent
DATA = ROOT / "data/ogb/citation-v2"
OUT = ROOT / "results/ogb.json"
SEED = 20261127
ALPHAS = [0, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
K = 2000


def load_features():
    cache = ROOT / "data/ogb/features_unit.npy"
    if not cache.exists():
        print("Reading 128-D node features", flush=True)
        t = time.perf_counter()
        frame = pd.read_csv(DATA / "raw/node-feat.csv.gz", header=None, dtype=np.float32)
        x = frame.to_numpy(copy=True)
        del frame
        x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
        np.save(cache, x)
        print(f"Features: {x.shape}, {time.perf_counter()-t:.1f}s", flush=True)
    return np.load(cache, mmap_mode="r")


def load_graph():
    cache = ROOT / "data/ogb/train_graph.npz"
    if not cache.exists():
        print("Building training-only citation graph", flush=True)
        t = time.perf_counter()
        train = torch.load(DATA / "split/time/train.pt", map_location="cpu", weights_only=False)
        n = 2927963
        src = np.asarray(train["source_node"], dtype=np.int32)
        dst = np.asarray(train["target_node"], dtype=np.int32)
        graph = sp.coo_matrix((np.ones(len(src), np.uint8), (src, dst)), shape=(n, n)).tocsr()
        graph.sum_duplicates()
        graph.data[:] = 1
        sp.save_npz(cache, graph, compressed=False)
        print(f"Graph: {graph.shape}, {graph.nnz} edges, {time.perf_counter()-t:.1f}s", flush=True)
    graph = sp.load_npz(cache).tocsr()
    return graph, graph.tocsc()


def select_questions(part, graph, excluded_sources=None):
    split = torch.load(DATA / f"split/time/{part}.pt", map_location="cpu", weights_only=False)
    source = np.asarray(split["source_node"])
    target = np.asarray(split["target_node"])
    negatives = np.asarray(split["target_node_neg"])
    eligible = np.flatnonzero(np.diff(graph.indptr)[source] >= 3)
    if excluded_sources is not None:
        eligible = eligible[~np.isin(source[eligible], list(excluded_sources))]
    rng = np.random.default_rng(SEED + (0 if part == "valid" else 1))
    selected = np.sort(rng.choice(eligible, size=min(K, len(eligible)), replace=False))
    questions = []
    for ix in selected:
        src, pos = int(source[ix]), int(target[ix])
        seeds = np.sort(graph.indices[graph.indptr[src]:graph.indptr[src+1]])[:3].astype(np.int64)
        candidates = np.r_[pos, negatives[ix]].astype(np.int64)
        questions.append((int(ix), src, pos, seeds, candidates))
    report = {"total": len(source), "eligible_after_filters": len(eligible), "excluded_fewer_than_3_references": int(np.sum(np.diff(graph.indptr)[source] < 3)), "excluded_selected_validation_sources": 0 if excluded_sources is None else int(np.isin(source, list(excluded_sources)).sum()), "selected": len(questions)}
    del split
    return questions, report


def cocitation_for_seed(seed, csc, csr):
    citers = csc.indices[csc.indptr[seed]:csc.indptr[seed+1]]
    if len(citers) == 0:
        return np.empty(0, np.int32), np.empty(0, np.int32)
    cols = csr[citers].indices
    ids, counts = np.unique(cols, return_counts=True)
    return ids, counts.astype(np.int32)


def lookup(ids, values, candidates):
    loc = np.searchsorted(ids, candidates)
    safe = np.minimum(loc, len(ids)-1)
    return np.where((loc < len(ids)) & (ids[safe] == candidates), values[safe], 0)


def get_scores(questions, feat, graph, csc, degree, part):
    text = np.empty((len(questions), 1001), np.float32)
    raw = np.empty_like(text)
    corrected = np.empty_like(text)
    pop = np.empty_like(text)
    targets_degree = np.empty(len(questions), np.int32)
    durations = []
    cache = {}
    for qi, (_, src, pos, seeds, candidates) in enumerate(questions):
        t0 = time.perf_counter()
        qvec = (np.asarray(feat[src]) + np.asarray(feat[seeds]).sum(axis=0)) / 4
        qvec /= max(np.linalg.norm(qvec), 1e-12)
        text[qi] = np.asarray(feat[candidates]) @ qvec
        counts = np.zeros(len(candidates), np.float32)
        for seed in seeds:
            seed = int(seed)
            if seed not in cache:
                cache[seed] = cocitation_for_seed(seed, csc, graph)
            ids, vals = cache[seed]
            if len(ids):
                counts += lookup(ids, vals, candidates)
        rawrow = np.log1p(counts)
        corrrow = rawrow / np.sqrt(degree[candidates].astype(np.float32)+1)
        raw[qi] = rawrow / max(float(rawrow.max()), 1e-12)
        corrected[qi] = corrrow / max(float(corrrow.max()), 1e-12)
        pop[qi] = degree[candidates]
        targets_degree[qi] = degree[pos]
        durations.append(time.perf_counter()-t0)
        if (qi+1) % 250 == 0:
            print(f"{part}: scored {qi+1}/{len(questions)}", flush=True)
    return {"text": text, "raw": raw, "corrected": corrected, "pop": pop}, targets_degree, durations


def ranks(scores, questions):
    # Scores of the answer (column zero) relative to the official 1,000 negatives.
    # Node-ID tie-breaking is stable across all models.
    cand = np.stack([q[4] for q in questions])
    pos_score = scores[:, :1]
    return 1 + np.sum((scores[:, 1:] > pos_score) | ((scores[:, 1:] == pos_score) & (cand[:, 1:] < cand[:, :1])), axis=1)


def metrics(r):
    r = np.asarray(r)
    hit = r <= 10
    return {"mrr": float(np.mean(1/r)), "hr10": float(np.mean(hit)), "ndcg10": float(np.mean(np.where(hit, 1/np.log2(r+1), 0)))}


def bootstrap(r1, r0):
    rng = np.random.default_rng(SEED+5)
    n = len(r1)
    ix = rng.integers(0, n, (1000, n))
    y1 = np.where(r1<=10, 1/np.log2(r1+1), 0)
    y0 = np.where(r0<=10, 1/np.log2(r0+1), 0)
    delta = (y1-y0)[ix].mean(axis=1)
    return [float(v) for v in np.quantile(delta, [.025,.975])]


def main():
    start = time.perf_counter()
    feat = load_features()
    graph, csc = load_graph()
    degree = np.diff(csc.indptr).astype(np.int32)
    graph_seconds = time.perf_counter()-start
    result = {"dataset": "ogbl-citation2", "seed": SEED, "questions_per_split": K, "candidate_count": 1001, "alpha_grid": ALPHAS, "preprocessing_seconds": graph_seconds}
    valid, info = select_questions("valid", graph)
    result["valid_selection"] = info
    vscores, _, vtimes = get_scores(valid, feat, graph, csc, degree, "valid")
    tuning = {}
    for method in ["raw", "corrected"]:
        measures = {}
        for alpha in ALPHAS:
            r = ranks((1-alpha)*vscores["text"]+alpha*vscores[method], valid)
            measures[str(alpha)] = metrics(r)
        # Preserve ascending-grid order for a deterministic tie-break.
        selected_alpha = max(ALPHAS, key=lambda a: measures[str(a)]["ndcg10"])
        tuning[method] = {"alpha": selected_alpha, "validation": measures}
        print(f"Validation selected {method} alpha={selected_alpha}", flush=True)
    result["tuning"] = tuning
    result["validation_scoring_seconds_per_query"] = float(np.mean(vtimes))
    # Do not inspect or tune against test until both alphas are fixed above.
    test, info = select_questions("test", graph)
    result["test_selection"] = info
    tscores, td, ttimes = get_scores(test, feat, graph, csc, degree, "test")
    rr = {"MostPop": ranks(tscores["pop"], test), "Text": ranks(tscores["text"], test)}
    for method in ["raw", "corrected"]:
        a = tuning[method]["alpha"]
        rr["Text+"+method] = ranks((1-a)*tscores["text"]+a*tscores[method], test)
    result["test"] = {name: metrics(r) for name,r in rr.items()}
    result["test_ndcg_delta_ci_vs_text"] = {name: bootstrap(r,rr["Text"]) for name,r in rr.items() if name!="Text"}
    result["slices"] = {}
    for label, mask in [("degree_0_2",td<=2),("degree_3_20",(td>=3)&(td<=20)),("degree_gt_20",td>20)]:
        slice_ = {"n":int(mask.sum()), "share":float(mask.mean())}
        if mask.any():
            slice_["metrics"] = {name: metrics(r[mask]) for name,r in rr.items()}
            slice_["ndcg_delta_ci_vs_text"] = {name: bootstrap(r[mask],rr["Text"][mask]) for name,r in rr.items() if name!="Text"}
        result["slices"][label] = slice_
    result["test_scoring_seconds_per_query"] = float(np.mean(ttimes))
    result["test_scoring_seconds_total"] = float(sum(ttimes))
    # Post-hoc robustness audit: official valid/test use the same source papers.
    # Keep the preregistered test above as primary and disclose that this extra
    # subset was added after inspecting the split. We do not retune either alpha.
    disjoint, info = select_questions("test", graph, {q[1] for q in valid})
    result["disjoint_test_selection"] = info
    dscores, dd, dtimes = get_scores(disjoint, feat, graph, csc, degree, "disjoint test")
    dr = {"MostPop": ranks(dscores["pop"], disjoint), "Text": ranks(dscores["text"], disjoint)}
    for method in ["raw", "corrected"]:
        a = tuning[method]["alpha"]
        dr["Text+"+method] = ranks((1-a)*dscores["text"]+a*dscores[method], disjoint)
    result["disjoint_test"] = {name: metrics(r) for name,r in dr.items()}
    result["disjoint_test_ndcg_delta_ci_vs_text"] = {name: bootstrap(r,dr["Text"]) for name,r in dr.items() if name!="Text"}
    result["disjoint_test_scoring_seconds_per_query"] = float(np.mean(dtimes))
    result["total_seconds"] = float(time.perf_counter()-start)
    result["cases"] = []
    for ix, q in enumerate(test):
        result["cases"].append({"split_row":q[0], "source":q[1], "target":q[2], "seeds":q[3].tolist(), "target_train_degree":int(td[ix]), "rank":{name:int(r[ix]) for name,r in rr.items()}, "text_score":float(tscores["text"][ix,0]), "raw_cocitation_score":float(tscores["raw"][ix,0]), "corrected_cocitation_score":float(tscores["corrected"][ix,0])})
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ["tuning","test","slices","total_seconds"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
