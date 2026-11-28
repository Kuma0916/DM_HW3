"""Measure warm-cache ranking component cost on the fixed 2,000 test queries."""

import json
import time
from pathlib import Path

import numpy as np

from ogb_experiment import cocitation_for_seed, load_features, load_graph, lookup, select_questions

ROOT = Path(__file__).parent


def run():
    feat = load_features()
    graph, csc = load_graph()
    degree = np.diff(csc.indptr)
    queries, _ = select_questions("test",graph)
    cache = {}
    def popularity():
        for _, _, _, _, cands in queries:
            degree[cands]
    def text():
        for _, src, _, seeds, cands in queries:
            q=(np.asarray(feat[src])+np.asarray(feat[seeds]).sum(axis=0))/4
            q/=max(np.linalg.norm(q),1e-12)
            np.asarray(feat[cands])@q
    def graphscore():
        for _, _, _, seeds, cands in queries:
            counts=np.zeros(len(cands),np.float32)
            for seed in seeds:
                seed=int(seed)
                if seed not in cache: cache[seed]=cocitation_for_seed(seed,csc,graph)
                ids,vals=cache[seed]
                if len(ids): counts+=lookup(ids,vals,cands)
            raw=np.log1p(counts)
            raw/=max(float(raw.max()),1e-12)
            corr=raw/np.sqrt(degree[cands].astype(np.float32)+1)
            corr/=max(float(corr.max()),1e-12)
    measures={}
    for name,func in [("popularity",popularity),("text",text),("graph_raw_and_corrected",graphscore)]:
        times=[]
        for _ in range(3):
            t=time.perf_counter();func();times.append(time.perf_counter()-t)
        measures[name]={"seconds_total_repeats":times,"median_ms_per_query":float(np.median(times)/len(queries)*1000)}
    measures["queries"]=len(queries)
    (ROOT/"results/cost.json").write_text(json.dumps(measures,indent=2)+"\n")
    print(json.dumps(measures,indent=2))


if __name__=="__main__":run()
