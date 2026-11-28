"""Share of hidden references with a pre-2019 co-citation path to a seed, by the reference's citation count under the
strict-time graph (evidence for reason R3). Output: results/path_by_slice.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); import ogb_experiment as E
graph, csc = E.load_graph(); years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); k = years[coo.row] <= 2018
strict = sp.csr_matrix((coo.data[k], (coo.row[k], coo.col[k])), shape=graph.shape); scsc = strict.tocsc()
deg = np.diff(scsc.indptr); test, _ = E.select_questions('test', graph)
has, d = [], []
for _, src, pos, seeds, _ in test:
    tc = scsc.indices[scsc.indptr[pos]:scsc.indptr[pos + 1]]
    has.append(any(len(np.intersect1d(tc, scsc.indices[scsc.indptr[s]:scsc.indptr[s + 1]])) for s in seeds)); d.append(deg[pos])
has, d = np.array(has), np.array(d)
out = {lab: float(has[m].mean()) for lab, m in (('degree_0_2', d <= 2), ('degree_3_20', (d >= 3) & (d <= 20)), ('degree_gt_20', d > 20))}
out['all'] = float(has.mean())
(ROOT / 'results/strict/path_by_slice.json').write_text(json.dumps(out, indent=1)); print(out)
