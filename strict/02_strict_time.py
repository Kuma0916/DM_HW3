"""Strict-time variant of the teammate's OGB experiment (HW3 spec: test-period interactions must not appear in the
training or processed data). The official training graph also holds citations made by other 2019 papers, the year
of every validation and test source. Here co-citation and popularity use only citations made by papers published
in 2018 or earlier. Questions, seeds (the source paper's own known references, an input of the task), candidates,
features, the alpha grid and the selection rule are those of ogb_experiment.py, whose functions are reused as is.
Output: results/strict_time.json"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

OUT = ROOT / Path('results/strict/strict_time.json')
CUT = 2018
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); keep = years[coo.row] <= CUT
strict = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=graph.shape)
strict_csc = strict.tocsc(); degree = np.diff(strict_csc.indptr).astype(np.int32)
res = {'cutoff_year_of_citing_paper': CUT, 'train_edges_full': int(graph.nnz), 'train_edges_strict': int(strict.nnz)}
valid, info = E.select_questions('valid', graph); res['valid_selection'] = info   # same questions and seeds as the original
vs, _, _ = E.get_scores(valid, feat, strict, strict_csc, degree, 'valid')
tuning = {}
for m in ['raw', 'corrected']:
    meas = {str(a): E.metrics(E.ranks((1 - a) * vs['text'] + a * vs[m], valid)) for a in E.ALPHAS}
    tuning[m] = {'alpha': max(E.ALPHAS, key=lambda a: meas[str(a)]['ndcg10']), 'validation': meas}
res['tuning'] = tuning
test, info = E.select_questions('test', graph); res['test_selection'] = info
ts, td, _ = E.get_scores(test, feat, strict, strict_csc, degree, 'test')
rr = {'MostPop': E.ranks(ts['pop'], test), 'Text': E.ranks(ts['text'], test)}
for m in ['raw', 'corrected']:
    a = tuning[m]['alpha']; rr['Text+' + m] = E.ranks((1 - a) * ts['text'] + a * ts[m], test)
res['test'] = {k: E.metrics(v) for k, v in rr.items()}
res['test_ndcg_delta_ci_vs_text'] = {k: E.bootstrap(v, rr['Text']) for k, v in rr.items() if k != 'Text'}
res['raw_vs_corrected_ndcg_delta_ci'] = E.bootstrap(rr['Text+raw'], rr['Text+corrected'])
res['slices'] = {}
for label, mask in [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]:
    res['slices'][label] = {'n': int(mask.sum()), 'metrics': {k: E.metrics(v[mask]) for k, v in rr.items()}}
OUT.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ['train_edges_full', 'train_edges_strict', 'tuning', 'test', 'raw_vs_corrected_ndcg_delta_ci']}, indent=1, default=lambda x: None)[:3000])
print('DONE strict time')
