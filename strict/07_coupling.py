"""Bibliographic coupling as a second processing of the same strict graph (citations made in 2018 or earlier).
Co-citation needs papers that cite the candidate, so it has no evidence for a candidate that nobody cited before
2019 (the R3 failures in 05_failures.py). Coupling uses the candidate's own reference list instead: b(c) counts the
papers cited both by c and by the known references, b = log1p(sum_s |refs(s) & refs(c)|), divided by its maximum
over the question's candidates. A 2019 candidate's own citations are excluded by the strict rule, as for co-citation.
Variants, each fused with text by one alpha chosen on validation NDCG@10 from the same grid, test scored once:
  coupling:      (1 - a) t + a b
  raw+coupling:  (1 - a) t + a (g_raw + b) / 2
Questions, seeds, candidates and features are those of ogb_experiment.py. Output: results/coupling.json"""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

RES = ROOT / 'results/strict'; CUT = 2018
st = json.loads((RES / 'strict_time.json').read_text()); A = {m: st['tuning'][m]['alpha'] for m in ('raw', 'corrected')}
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); keep = years[coo.row] <= CUT
strict = sp.csr_matrix((np.ones(keep.sum(), np.float32), (coo.row[keep], coo.col[keep])), shape=graph.shape)
scsc = strict.tocsc(); degree = np.diff(scsc.indptr).astype(np.int32); outdeg = np.diff(strict.indptr)


def coupling(questions):
    b = np.empty((len(questions), 1001), np.float32); dur = []
    for qi, (_, src, pos, seeds, cands) in enumerate(questions):
        t0 = time.perf_counter()
        v = np.asarray(strict[np.asarray(seeds, np.int64)].sum(axis=0)).ravel()
        cnt = np.asarray(strict[np.asarray(cands, np.int64)] @ v).ravel()
        row = np.log1p(cnt); b[qi] = row / max(float(row.max()), 1e-12); dur.append(time.perf_counter() - t0)
    return b, dur


FUSE = {'coupling': lambda s, a: (1 - a) * s['text'] + a * s['bc'],
        'raw+coupling': lambda s, a: (1 - a) * s['text'] + a * (s['raw'] + s['bc']) / 2}
valid, _ = E.select_questions('valid', graph)
vs, _, _ = E.get_scores(valid, feat, strict, scsc, degree, 'valid'); vs['bc'], _ = coupling(valid)
out = {'tuning': {}}
for name, f in FUSE.items():
    meas = {str(a): E.metrics(E.ranks(f(vs, a), valid)) for a in E.ALPHAS}
    out['tuning'][name] = {'alpha': max(E.ALPHAS, key=lambda a: meas[str(a)]['ndcg10']), 'validation': meas}
test, _ = E.select_questions('test', graph)
ts, td, _ = E.get_scores(test, feat, strict, scsc, degree, 'test'); ts['bc'], dur = coupling(test)
out['coupling_ms_per_query'] = 1000 * float(np.mean(dur))
rr = {'MostPop': E.ranks(ts['pop'], test), 'Text': E.ranks(ts['text'], test)}
for m in ('raw', 'corrected'):
    rr['Text+' + m] = E.ranks((1 - A[m]) * ts['text'] + A[m] * ts[m], test)
for name, f in FUSE.items():
    rr['Text+' + name] = E.ranks(f(ts, out['tuning'][name]['alpha']), test)
out['test'] = {k: E.metrics(v) for k, v in rr.items()}
out['ci_vs_text'] = {k: E.bootstrap(v, rr['Text']) for k, v in rr.items() if k != 'Text'}
out['ci_vs_raw'] = {k: E.bootstrap(rr[k], rr['Text+raw']) for k in ('Text+coupling', 'Text+raw+coupling')}
cand_has_bc = ts['bc'] > 0; cand_has_cc = ts['raw'] > 0
out['reference_with_evidence'] = {'cocitation': float(cand_has_cc[:, 0].mean()), 'coupling': float(cand_has_bc[:, 0].mean()),
                                  'either': float((cand_has_cc[:, 0] | cand_has_bc[:, 0]).mean())}
out['slices'] = {}
for lab, mask in [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]:
    out['slices'][lab] = {'n': int(mask.sum()), 'metrics': {k: E.metrics(v[mask]) for k, v in rr.items()},
                          'ci_vs_text': {k: E.bootstrap(rr[k][mask], rr['Text'][mask]) for k in rr if k != 'Text'},
                          'ci_vs_raw': {k: E.bootstrap(rr[k][mask], rr['Text+raw'][mask]) for k in ('Text+coupling', 'Text+raw+coupling', 'Text+corrected')},
                          'evidence': {'cocitation': float(cand_has_cc[mask, 0].mean()), 'coupling': float(cand_has_bc[mask, 0].mean())}}
out['worse_than_text'] = {k: float((rr[k] > rr['Text']).mean()) for k in rr if k.startswith('Text+')}
(RES / 'coupling.json').write_text(json.dumps(out, indent=1))
print({k: out['tuning'][k]['alpha'] for k in out['tuning']}, 'ms/q', round(out['coupling_ms_per_query'], 2))
print({k: round(v['ndcg10'], 3) for k, v in out['test'].items()})
print('ci_vs_raw', out['ci_vs_raw']); print('evidence', out['reference_with_evidence']); print('worse', out['worse_than_text'])
for lab, v in out['slices'].items():
    print(lab, v['n'], {k: round(x['ndcg10'], 3) for k, x in v['metrics'].items()}, v['ci_vs_raw'], v['evidence'])
print('DONE coupling')
