"""Final evaluation of every method of the paper under the strict-time setting, in one run so that all tables, the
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
A = {'raw': st['tuning']['raw']['alpha'], 'corrected': st['tuning']['corrected']['alpha'],
     'coupling': cp['tuning']['coupling']['alpha'], 'both': cp['tuning']['raw+coupling']['alpha']}
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
t0 = time.perf_counter()
coo = graph.tocoo(); keep = years[coo.row] <= CUT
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


test, _ = E.select_questions('test', graph); valid, _ = E.select_questions('valid', graph)
s, td, rr, fused, bc0, dcc, dbc = score(test, 'test')
out['ms_per_query'] = {'text_and_cocitation': 1000 * float(np.mean(dcc)), 'coupling': 1000 * float(np.mean(dbc))}
out['test'] = {k: E.metrics(v) for k, v in rr.items()}
out['ci_vs_text'] = {k: E.bootstrap(v, rr['Text']) for k, v in rr.items() if k != 'Text'}
out['ci_vs_raw'] = {k: E.bootstrap(rr[k], rr['Text+raw']) for k in ('Text+corrected', 'Text+coupling', 'Text+both')}
SL = [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]
cc, bc = s['raw'] > 0, s['bc'] > 0
out['slices'] = {}
for lab, m in SL:
    out['slices'][lab] = {'n': int(m.sum()), 'share': float(m.mean()), 'metrics': {k: E.metrics(v[m]) for k, v in rr.items()},
                          'ci_vs_text': {k: E.bootstrap(v[m], rr['Text'][m]) for k, v in rr.items() if k != 'Text'},
                          'ci_vs_raw': {k: E.bootstrap(rr[k][m], rr['Text+raw'][m]) for k in ('Text+corrected', 'Text+coupling', 'Text+both')},
                          'evidence': {'cocitation': float(cc[m, 0].mean()), 'coupling': float(bc[m, 0].mean()),
                                       'either': float((cc[m, 0] | bc[m, 0]).mean())},
                          'worse_than_text': {k: float((rr[k][m] > rr['Text'][m]).mean()) for k in rr if k.startswith('Text+')}}
out['evidence'] = {'cocitation': float(cc[:, 0].mean()), 'coupling': float(bc[:, 0].mean()), 'either': float((cc[:, 0] | bc[:, 0]).mean())}
for k, ev in (('Text+raw', cc), ('Text+both', cc | bc)):
    top = np.argsort(-fused[k], axis=1, kind='stable')[:, :10]
    out.setdefault('top10_with_evidence', {})[k] = float(np.take_along_axis(ev, top, axis=1).mean())
noev = ~(cc[:, 0] | bc[:, 0])
out['failures'] = {k: {'worse_share': float((rr[k] > rr['Text']).mean()),
                       'worse_without_own_evidence': float(((rr[k] > rr['Text']) & (~cc[:, 0] if k == 'Text+raw' else noev)).sum() / max((rr[k] > rr['Text']).sum(), 1))}
                   for k in ('Text+raw', 'Text+both')}

vs, _, _ = E.get_scores(valid, feat, strict, scsc, degree, 'valid'); vs['bc'], _, _ = coupling(valid)
out['valid_alpha_curve_both'] = {str(a): E.metrics(E.ranks((1 - a) * vs['text'] + a * (vs['raw'] + vs['bc']) / 2, valid))['ndcg10'] for a in E.ALPHAS}

disjoint, info = E.select_questions('test', graph, {q[1] for q in valid})
_, _, dr, _, _, _, _ = score(disjoint, 'disjoint')
out['disjoint_test'] = {'selection': info, 'metrics': {k: E.metrics(v) for k, v in dr.items()},
                        'ci_vs_text': {k: E.bootstrap(v, dr['Text']) for k, v in dr.items() if k != 'Text'},
                        'ci_both_vs_raw': E.bootstrap(dr['Text+both'], dr['Text+raw'])}

# cases: the four rows of strict_analysis.json, plus the first row (by split row) where the combined method pushes a
# reference that text alone ranks in the top three out of the top ten
old = json.loads((RES / 'strict_analysis.json').read_text())['cases']
rows = {c['case']: c['split_row'] for c in old}
byrow = {q[0]: i for i, q in enumerate(test)}
order = np.argsort([q[0] for q in test])
rule = lambda i: rr['Text'][i] <= 3 and rr['Text+both'][i] > 10
hit = next((int(i) for i in order if rule(i)), None)
out['both_hurts_count'] = int(sum(rule(i) for i in range(len(test))))
sel = [(k, byrow[r]) for k, r in rows.items() if r in byrow and k in ('helps, low degree', 'raw beats corrected, high degree', 'hurts', 'teammate row 6053')]
if hit is not None:
    sel.append(('combined hurts', hit))
mapping = pd.read_csv(E.DATA / 'mapping/nodeidx2paperid.csv.gz', usecols=['paper id'], dtype=np.int64)['paper id'].to_numpy()
cases = []
for name, i in sel:
    _, src, pos, seeds, cands = test[i]
    shared = {}
    for sd in seeds:
        common = np.intersect1d(strict.indices[strict.indptr[pos]:strict.indptr[pos + 1]], strict.indices[strict.indptr[sd]:strict.indptr[sd + 1]])
        shared[int(sd)] = [int(x) for x in common[:3]]
    cases.append({'case': name, 'split_row': test[i][0], 'source': int(src), 'target': int(pos), 'seeds': [int(x) for x in seeds],
                  'target_degree_strict': int(td[i]), 'coupling_count': int(bc0[i]), 'rank': {k: int(v[i]) for k, v in rr.items()},
                  'shared_references': shared})
ids = {n for c in cases for n in [c['source'], c['target'], *c['seeds'], *[x for v in c['shared_references'].values() for x in v]]}
mags = {n: int(mapping[n]) for n in ids}; titles = {}
try:
    q = urllib.parse.urlencode({'filter': 'ids.mag:' + '|'.join(map(str, mags.values())), 'select': 'id,title,publication_year,ids', 'per-page': 100})
    req = urllib.request.Request('https://api.openalex.org/works?' + q, headers={'User-Agent': 'NYCU-DM-HW3/1.0 (academic research)'})
    for w in json.load(urllib.request.urlopen(req, timeout=30))['results']:
        if w.get('ids', {}).get('mag'):
            titles[int(w['ids']['mag'])] = {'title': w['title'], 'year': w['publication_year']}
except Exception as e:
    out['title_lookup_error'] = str(e)
for c in cases:
    c['papers'] = {str(n): {'mag': mags[n], **titles.get(mags[n], {})} for n in mags if n in {c['source'], c['target'], *c['seeds'], *[x for v in c['shared_references'].values() for x in v]}}
out['cases'] = cases
(RES / 'final.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: out[k] for k in ('alphas', 'ms_per_query', 'evidence', 'top10_with_evidence', 'failures', 'both_hurts_count')}, indent=1))
print({k: round(v['ndcg10'], 3) for k, v in out['test'].items()}, out['ci_vs_raw'])
for lab, v in out['slices'].items():
    print(lab, v['n'], {k: round(x['ndcg10'], 3) for k, x in v['metrics'].items()}, v['ci_vs_raw']['Text+both'], v['ci_vs_text']['Text+both'], v['evidence'])
print('disjoint', {k: round(v['ndcg10'], 3) for k, v in out['disjoint_test']['metrics'].items()}, out['disjoint_test']['ci_both_vs_raw'])
print('alpha curve', out['valid_alpha_curve_both'])
for c in cases:
    print(c['case'], c['split_row'], c['target_degree_strict'], c['coupling_count'], c['rank'], c['papers'].get(str(c['target']), {}).get('title'), '|', c['papers'].get(str(c['source']), {}).get('title'))
print('DONE final')
