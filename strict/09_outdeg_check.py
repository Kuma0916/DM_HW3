"""Sanity check for coupling: does ranking by the number of references alone (out-degree) explain its gain?
Output: results/strict/outdeg_check.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); import ogb_experiment as E
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); keep = years[coo.row] <= 2018
strict = sp.csr_matrix((np.ones(keep.sum(), np.float32), (coo.row[keep], coo.col[keep])), shape=graph.shape)
outdeg = np.diff(strict.indptr); scsc = strict.tocsc(); degree = np.diff(scsc.indptr).astype(np.int32)
res = {}
for part in ('valid', 'test'):
    q, _ = E.select_questions(part, graph)
    s, td, _ = E.get_scores(q, feat, strict, scsc, degree, part)
    C = np.stack([x[4] for x in q]); od = np.log1p(outdeg[C]).astype(np.float32); od /= np.maximum(od.max(1, keepdims=True), 1e-12)
    has = (outdeg[C] > 0).astype(np.float32)
    r = {'outdeg_only': E.ranks(od, q), 'has_refs_only': E.ranks(has, q)}
    for a in (0.2, 0.4, 0.6):
        r[f'text+outdeg a={a}'] = E.ranks((1 - a) * s['text'] + a * od, q)
    res[part] = {k: round(E.metrics(v)['ndcg10'], 3) for k, v in r.items()}
    res[part]['share_pos_has_refs'] = float((outdeg[C[:, 0]] > 0).mean()); res[part]['share_neg_has_refs'] = float((outdeg[C[:, 1:]] > 0).mean())
    low = td <= 2; res[part]['low_text+outdeg a=0.6'] = round(E.metrics(r['text+outdeg a=0.6'][low])['ndcg10'], 3)
print(json.dumps(res, indent=1))
(ROOT / 'results/strict/outdeg_check.json').write_text(json.dumps(res, indent=1))
