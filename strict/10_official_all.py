"""Official-split counterpart of 08_final.py: the same questions, candidates and methods, with all citation
evidence and popularity built from OGB's full training graph, which includes citations made by other 2019 papers.
Alphas are chosen again on validation NDCG@10 under this graph. Slices use the strict-graph citation count, so both
settings group the same questions. Output: results/official_all.json
(Original header of 08_final.py follows.) Final evaluation of every method of the paper under the strict-time setting, in one run so that all tables, the
slice figure and the text share the same scores. Methods: MostPop, Text, and Text fused with raw co-citation,
degree-corrected co-citation, bibliographic coupling, and co-citation plus coupling. Alphas are the validation
choices of 02_strict_time.py (co-citation) and 07_coupling.py (coupling); the test is scored with them once.
Also: slices by the withheld reference's citation count, source-disjoint test, evidence coverage, failures,
validation alpha curve of the combined method, the case rows with coupling evidence, and timing.
Output: results/final.json"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

RES = ROOT / 'results/strict'; CUT = 2018
st = json.loads((RES / 'strict_time.json').read_text()); cp = json.loads((RES / 'coupling.json').read_text())
A = {}
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
t0 = time.perf_counter()
coo = graph.tocoo(); keep = np.ones(len(coo.row), bool)   # official graph: keep every training citation
strict_keep = years[coo.row] <= CUT
strict = sp.csr_matrix((np.ones(keep.sum(), np.float32), (coo.row[keep], coo.col[keep])), shape=graph.shape)
scsc = strict.tocsc(); degree = np.diff(scsc.indptr).astype(np.int32)
out = {'alphas': A, 'strict_graph_build_seconds': time.perf_counter() - t0}


def coupling(questions):
    b = np.empty((len(questions), 1001), np.float32); cnt0 = np.empty(len(questions), np.int64); dur = []
    for qi, (_, src, pos, seeds, cands) in enumerate(questions):
        t = time.perf_counter()
        v = np.asarray(strict[np.asarray(seeds, np.int64)].sum(axis=0)).ravel()
        cnt = np.asarray(strict[np.asarray(cands, np.int64)] @ v).ravel()
        row = np.log1p(cnt); b[qi] = row / max(float(row.max()), 1e-12); cnt0[qi] = int(cnt[0]); dur.append(time.perf_counter() - t)
    return b, cnt0, dur


def score(questions, label):
    s, td, dcc = E.get_scores(questions, feat, strict, scsc, degree, label)
    s['bc'], bc0, dbc = coupling(questions)
    f = {'Text+raw': (1 - A['raw']) * s['text'] + A['raw'] * s['raw'],
         'Text+corrected': (1 - A['corrected']) * s['text'] + A['corrected'] * s['corrected'],
         'Text+coupling': (1 - A['coupling']) * s['text'] + A['coupling'] * s['bc'],
         'Text+both': (1 - A['both']) * s['text'] + A['both'] * (s['raw'] + s['bc']) / 2}
    rr = {'MostPop': E.ranks(s['pop'], questions), 'Text': E.ranks(s['text'], questions)}
    rr.update({k: E.ranks(v, questions) for k, v in f.items()})
    return s, td, rr, f, bc0, dcc, dbc



sdeg = np.bincount(coo.col[strict_keep], minlength=graph.shape[0])
valid, _ = E.select_questions('valid', graph); test, _ = E.select_questions('test', graph)
vs, _, _ = E.get_scores(valid, feat, strict, scsc, degree, 'valid'); vs['bc'], _, _ = coupling(valid)
FU = {'raw': lambda s_, a: (1 - a) * s_['text'] + a * s_['raw'], 'corrected': lambda s_, a: (1 - a) * s_['text'] + a * s_['corrected'],
      'coupling': lambda s_, a: (1 - a) * s_['text'] + a * s_['bc'], 'both': lambda s_, a: (1 - a) * s_['text'] + a * (s_['raw'] + s_['bc']) / 2}
for m, f in FU.items():
    A[m] = max(E.ALPHAS, key=lambda a: E.metrics(E.ranks(f(vs, a), valid))['ndcg10'])
s_, _, _ = E.get_scores(test, feat, strict, scsc, degree, 'test'); s_['bc'], _, _ = coupling(test)
rr = {'MostPop': E.ranks(s_['pop'], test), 'Text': E.ranks(s_['text'], test)}
for m, f in FU.items():
    rr['Text+' + {'raw': 'raw', 'corrected': 'corrected', 'coupling': 'coupling', 'both': 'both'}[m]] = E.ranks(f(s_, A[m]), test)
td = sdeg[np.array([q[2] for q in test])]
out = {'alphas': A, 'test': {k: E.metrics(v) for k, v in rr.items()}, 'slices_by_strict_count': {}}
for lab, m in [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]:
    out['slices_by_strict_count'][lab] = {'n': int(m.sum()), 'metrics': {k: E.metrics(v[m]) for k, v in rr.items()}}
fi = json.loads((RES / 'final.json').read_text())
for lab in out['slices_by_strict_count']:
    assert out['slices_by_strict_count'][lab]['n'] == fi['slices'][lab]['n'], lab
(RES / 'official_all.json').write_text(json.dumps(out, indent=1))
print(A); print({k: round(v['ndcg10'], 3) for k, v in out['test'].items()})
for lab, v in out['slices_by_strict_count'].items():
    print(lab, v['n'], {k: round(x['ndcg10'], 3) for k, x in v['metrics'].items()})
print('DONE official all')
