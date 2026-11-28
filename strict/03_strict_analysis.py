"""Analyses for Sections 7 and 8 under the strict-time setting of 02_strict_time.py (co-citation and popularity from
citations made in 2018 or earlier), reusing the teammate's ogb_experiment.py functions and the alphas that
02_strict_time.py selected on validation.
- source-disjoint test (same rule as the teammate's audit addendum)
- paired bootstrap of every slice against Text and of raw against corrected
- explanation coverage: share of top-10 recommendations and of hidden references that have a co-citation path
- cases: the first test rows (by split row) that meet each case rule, plus the teammate's three fixed rows
- cost: time to build the strict graph
Paper titles come from OpenAlex after ranking, for display only. Output: results/strict_analysis.json"""
import json, sys, time, urllib.parse, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

RES = ROOT / 'results/strict'; CUT = 2018
tune = json.loads((RES / 'strict_time.json').read_text())['tuning']; A = {m: tune[m]['alpha'] for m in ('raw', 'corrected')}
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
t0 = time.perf_counter()
coo = graph.tocoo(); keep = years[coo.row] <= CUT
strict = sp.csr_matrix((coo.data[keep], (coo.row[keep], coo.col[keep])), shape=graph.shape); scsc = strict.tocsc()
degree = np.diff(scsc.indptr).astype(np.int32)
out = {'alphas': A, 'strict_graph_build_seconds': time.perf_counter() - t0}


def run(questions, label):
    s, td, durations = E.get_scores(questions, feat, strict, scsc, degree, label)
    rr = {'MostPop': E.ranks(s['pop'], questions), 'Text': E.ranks(s['text'], questions)}
    fused = {}
    for m in ('raw', 'corrected'):
        fused[m] = (1 - A[m]) * s['text'] + A[m] * s[m]; rr['Text+' + m] = E.ranks(fused[m], questions)
    return s, td, rr, fused, durations


valid, _ = E.select_questions('valid', graph)
test, _ = E.select_questions('test', graph)
s, td, rr, fused, dur = run(test, 'test')
out['test_scoring_ms_per_query'] = 1000 * float(np.mean(dur))
out['test'] = {k: E.metrics(v) for k, v in rr.items()}
out['slices'] = {}
for lab, mask in [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]:
    out['slices'][lab] = {'n': int(mask.sum()), 'share': float(mask.mean()),
                          'metrics': {k: E.metrics(v[mask]) for k, v in rr.items()},
                          'ci_vs_text': {k: E.bootstrap(v[mask], rr['Text'][mask]) for k, v in rr.items() if k != 'Text'},
                          'ci_raw_minus_corrected': E.bootstrap(rr['Text+raw'][mask], rr['Text+corrected'][mask])}
out['ci_vs_text'] = {k: E.bootstrap(v, rr['Text']) for k, v in rr.items() if k != 'Text'}
out['ci_raw_minus_corrected'] = E.bootstrap(rr['Text+raw'], rr['Text+corrected'])

disjoint, info = E.select_questions('test', graph, {q[1] for q in valid})
_, _, dr, _, _ = run(disjoint, 'disjoint')
out['disjoint_test'] = {'selection': info, 'metrics': {k: E.metrics(v) for k, v in dr.items()},
                        'ci_vs_text': {k: E.bootstrap(v, dr['Text']) for k, v in dr.items() if k != 'Text'}}

# explanation coverage: a recommendation is explainable when some pre-2019 paper cites it together with a seed
has_path = (s['raw'] > 0)
for m in ('raw', 'corrected'):
    top = np.argsort(-fused[m], axis=1, kind='stable')[:, :10]
    out[f'top10_with_cocitation_path_{m}'] = float(np.take_along_axis(has_path, top, axis=1).mean())
out['hidden_reference_with_cocitation_path'] = float(has_path[:, 0].mean())

# cases: first split row meeting each rule
cases_rule = {
    'helps, low degree': lambda i: td[i] <= 2 and rr['Text'][i] > 10 and rr['Text+corrected'][i] <= 10,
    'hurts': lambda i: rr['Text'][i] <= 3 and rr['Text+raw'][i] > 10 and rr['Text+corrected'][i] > 10,
    'raw beats corrected, high degree': lambda i: td[i] > 20 and rr['Text+raw'][i] <= 3 and rr['Text+corrected'][i] > 10,
    'corrected beats raw, low degree': lambda i: td[i] <= 20 and rr['Text+corrected'][i] <= 3 and rr['Text+raw'][i] > 10}
order = np.argsort([q[0] for q in test])
cases = []
for name, rule in cases_rule.items():
    hit = next((int(i) for i in order if rule(i)), None)
    out.setdefault('case_rule_counts', {})[name] = int(sum(rule(i) for i in range(len(test))))
    if hit is not None:
        cases.append((name, hit))
for row in (6053, 196, 6050):   # the teammate's three fixed rows
    ix = next((i for i, q in enumerate(test) if q[0] == row), None)
    if ix is not None:
        cases.append((f'teammate row {row}', ix))
mapping = pd.read_csv(E.DATA / 'mapping/nodeidx2paperid.csv.gz', usecols=['paper id'], dtype=np.int64)['paper id'].to_numpy()
recs, nodes = [], set()
for name, i in cases:
    _, src, pos, seeds, cands = test[i]
    bridges = []
    for sd in seeds:
        shared = np.intersect1d(scsc.indices[scsc.indptr[pos]:scsc.indptr[pos + 1]], scsc.indices[scsc.indptr[sd]:scsc.indptr[sd + 1]])
        bridges.append({'seed': int(sd), 'shared_citers': int(len(shared)), 'example_citer': int(shared[0]) if len(shared) else None})
        if len(shared):
            nodes.add(int(shared[0]))
    nodes.update([src, pos, *map(int, seeds)])
    recs.append({'case': name, 'split_row': test[i][0], 'source': src, 'target': pos, 'seeds': list(map(int, seeds)),
                 'target_degree_strict': int(td[i]), 'rank': {k: int(v[i]) for k, v in rr.items()}, 'bridges': bridges})
mags = {n: int(mapping[n]) for n in nodes}; titles = {}
try:
    q = urllib.parse.urlencode({'filter': 'ids.mag:' + '|'.join(map(str, mags.values())), 'select': 'id,title,publication_year,ids', 'per-page': 100})
    req = urllib.request.Request('https://api.openalex.org/works?' + q, headers={'User-Agent': 'NYCU-DM-HW3/1.0 (academic research)'})
    for w in json.load(urllib.request.urlopen(req, timeout=30))['results']:
        if w.get('ids', {}).get('mag'):
            titles[int(w['ids']['mag'])] = {'title': w['title'], 'year': w['publication_year']}
except Exception as e:
    out['title_lookup_error'] = str(e)
for r in recs:
    ids = [r['source'], r['target'], *r['seeds']] + [b['example_citer'] for b in r['bridges'] if b['example_citer'] is not None]
    r['papers'] = {str(n): {'mag': mags[n], **titles.get(mags[n], {})} for n in ids}
out['cases'] = recs
(RES / 'strict_analysis.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps({k: out[k] for k in out if k not in ('cases',)}, indent=1)[:4000])
print('DONE strict analysis')
