"""Path-gated fusion under the strict-time setting, the follow-up suggested by the error analysis (05_failures.py):
raw co-citation loses to text mostly when the withheld reference has no co-citation path, because every candidate
with a path is pushed above it. The gated score keeps the text score for candidates without a path and fuses only
candidates that have one: score = t if g == 0 else (1 - alpha) t + alpha g. alpha is chosen on validation NDCG@10
from the same grid and the test is scored once. Everything else is as in 02_strict_time.py.
Output: results/path_gate.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

RES = ROOT / 'results/strict'; CUT = 2018
st = json.loads((RES / 'strict_time.json').read_text()); A = {m: st['tuning'][m]['alpha'] for m in ('raw', 'corrected')}
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); keep = years[coo.row] <= CUT
strict = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=graph.shape); scsc = strict.tocsc()
degree = np.diff(scsc.indptr).astype(np.int32)


def linear(s, m, a):
    return (1 - a) * s['text'] + a * s[m]


def gated(s, m, a):
    return np.where(s[m] > 0, (1 - a) * s['text'] + a * s[m], s['text'])


valid, _ = E.select_questions('valid', graph)
vs, _, _ = E.get_scores(valid, feat, strict, scsc, degree, 'valid')
out = {'tuning': {}}
for m in ('raw', 'corrected'):
    meas = {str(a): E.metrics(E.ranks(gated(vs, m, a), valid)) for a in E.ALPHAS}
    out['tuning'][m] = {'alpha': max(E.ALPHAS, key=lambda a: meas[str(a)]['ndcg10']), 'validation': meas}
test, _ = E.select_questions('test', graph)
ts, td, _ = E.get_scores(test, feat, strict, scsc, degree, 'test')
rr = {'Text': E.ranks(ts['text'], test)}
for m in ('raw', 'corrected'):
    rr['Text+' + m] = E.ranks(linear(ts, m, A[m]), test)
    rr['Gated+' + m] = E.ranks(gated(ts, m, out['tuning'][m]['alpha']), test)
out['test'] = {k: E.metrics(v) for k, v in rr.items()}
out['ci_gated_minus_linear'] = {m: E.bootstrap(rr['Gated+' + m], rr['Text+' + m]) for m in ('raw', 'corrected')}
out['ci_gated_vs_text'] = {m: E.bootstrap(rr['Gated+' + m], rr['Text']) for m in ('raw', 'corrected')}
has_path = ts['raw'][:, 0] > 0
out['by_path'] = {lab: {'n': int(mask.sum()), 'metrics': {k: E.metrics(v[mask]) for k, v in rr.items()}}
                  for lab, mask in (('reference_has_path', has_path), ('reference_no_path', ~has_path))}
out['slices'] = {}
for lab, mask in [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]:
    out['slices'][lab] = {'n': int(mask.sum()), 'metrics': {k: E.metrics(v[mask]) for k, v in rr.items()},
                          'ci_gated_minus_linear': {m: E.bootstrap(rr['Gated+' + m][mask], rr['Text+' + m][mask]) for m in ('raw', 'corrected')}}
for m in ('raw', 'corrected'):
    out.setdefault('worse_than_text', {})[m] = {'linear': float((rr['Text+' + m] > rr['Text']).mean()),
                                               'gated': float((rr['Gated+' + m] > rr['Text']).mean())}
(RES / 'path_gate.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('test', 'ci_gated_minus_linear', 'worse_than_text')}, indent=1))
print({m: out['tuning'][m]['alpha'] for m in out['tuning']})
for lab, v in out['slices'].items():
    print(lab, v['n'], {k: round(x['ndcg10'], 3) for k, x in v['metrics'].items()}, v['ci_gated_minus_linear'])
for lab, v in out['by_path'].items():
    print(lab, v['n'], {k: round(x['ndcg10'], 3) for k, x in v['metrics'].items()})
print('DONE path gate')
