"""Checks prompted by the 2026-11-30 LLM TA Judge feedback, all under the strict-time setting of 08_final.py unless
stated. Alphas are those of 08_final.py unless a check re-tunes them on validation.
1. official minus strict: paired bootstrap of NDCG@10 on the same test questions (all and cited <= 2 times)
2. known references: three drawn at random from the source's references (fixed seed) instead of the three smallest
   node IDs
3. question sampling: three further samples of 2,000 validation and 2,000 test questions, alphas re-tuned on each
4. evidence-adaptive averaging: average only the evidences a candidate has, (g + b) / max(1, [g > 0] + [b > 0]),
   alpha tuned on validation (the R4 fix)
5. harder negatives: rank the withheld reference only among negatives that also have co-citation or coupling evidence
Output: results/judge_checks.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ogb_experiment as E

RES = ROOT / 'results/strict'; CUT = 2018
fi = json.loads((RES / 'final.json').read_text()); A = fi['alphas']
feat = E.load_features(); graph, csc = E.load_graph()
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo()


def build(keep):
    g = sp.csr_matrix((np.ones(keep.sum(), np.float32), (coo.row[keep], coo.col[keep])), shape=graph.shape)
    c = g.tocsc(); return g, c, np.diff(c.indptr).astype(np.int32)


strict, scsc, sdeg = build(years[coo.row] <= CUT)
full, fcsc, fdeg = build(np.ones(len(coo.row), bool))


def coupling(G, questions):
    b = np.empty((len(questions), 1001), np.float32)
    for qi, (_, src, pos, seeds, cands) in enumerate(questions):
        v = np.asarray(G[np.asarray(seeds, np.int64)].sum(axis=0)).ravel()
        row = np.log1p(np.asarray(G[np.asarray(cands, np.int64)] @ v).ravel()); b[qi] = row / max(float(row.max()), 1e-12)
    return b


def scores(G, C, D, questions, label):
    s, td, _ = E.get_scores(questions, feat, G, C, D, label); s['bc'] = coupling(G, questions); return s, td


def adaptive(s):
    n = np.maximum((s['raw'] > 0).astype(np.float32) + (s['bc'] > 0), 1)
    return (s['raw'] + s['bc']) / n


FUSE = {'Text+raw': lambda s, a: (1 - a) * s['text'] + a * s['raw'],
        'Text+corrected': lambda s, a: (1 - a) * s['text'] + a * s['corrected'],
        'Text+coupling': lambda s, a: (1 - a) * s['text'] + a * s['bc'],
        'Text+both': lambda s, a: (1 - a) * s['text'] + a * (s['raw'] + s['bc']) / 2,
        'Text+adaptive': lambda s, a: (1 - a) * s['text'] + a * adaptive(s)}
KEY = {'Text+raw': 'raw', 'Text+corrected': 'corrected', 'Text+coupling': 'coupling', 'Text+both': 'both'}


def ranks_all(s, q, alphas):
    r = {'Text': E.ranks(s['text'], q)}
    for k, f in FUSE.items():
        if k in alphas:
            r[k] = E.ranks(f(s, alphas[k]), q)
    return r


def tune(s, q, keys):
    return {k: max(E.ALPHAS, key=lambda a: E.metrics(E.ranks(FUSE[k](s, a), q))['ndcg10']) for k in keys}


ndcg = lambda r: E.metrics(r)['ndcg10']
out = {}
valid, _ = E.select_questions('valid', graph); test, _ = E.select_questions('test', graph)
vs, _ = scores(strict, scsc, sdeg, valid, 'valid'); ts, td = scores(strict, scsc, sdeg, test, 'test')
alphas = {k: A[v] for k, v in KEY.items()}
alphas['Text+adaptive'] = tune(vs, valid, ['Text+adaptive'])['Text+adaptive']
rs = ranks_all(ts, test, alphas)
low = td <= 2

# 4. adaptive averaging
out['adaptive'] = {'alpha': alphas['Text+adaptive'], 'test_ndcg10': ndcg(rs['Text+adaptive']), 'both_ndcg10': ndcg(rs['Text+both']),
                   'ci_adaptive_minus_both': E.bootstrap(rs['Text+adaptive'], rs['Text+both']),
                   'slices': {lab: {'adaptive': ndcg(rs['Text+adaptive'][m]), 'both': ndcg(rs['Text+both'][m]), 'raw': ndcg(rs['Text+raw'][m]),
                                    'ci_adaptive_minus_both': E.bootstrap(rs['Text+adaptive'][m], rs['Text+both'][m])}
                              for lab, m in (('degree_0_2', low), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20))}}

# 1. official minus strict, same questions, alphas re-tuned on the official graph as in 10_official_all.py
oa = json.loads((RES / 'official_all.json').read_text())['alphas']
fs, _ = scores(full, fcsc, fdeg, test, 'test-official')
ro = ranks_all(fs, test, {k: oa[v] for k, v in KEY.items()})
out['official_minus_strict'] = {k: {'all': E.bootstrap(ro[k], rs[k]), 'low': E.bootstrap(ro[k][low], rs[k][low]),
                                    'delta_all': ndcg(ro[k]) - ndcg(rs[k]), 'delta_low': ndcg(ro[k][low]) - ndcg(rs[k][low])}
                                for k in KEY}

# 5. harder negatives: only negatives with co-citation or coupling evidence compete with the withheld reference
ev = (ts['raw'] > 0) | (ts['bc'] > 0)
hard = {}
for k, sc in [('Text', ts['text'])] + [(k, FUSE[k](ts, alphas[k])) for k in ('Text+raw', 'Text+coupling', 'Text+both')]:
    r = np.empty(len(test), np.int64)
    for i in range(len(test)):
        negs = np.flatnonzero(ev[i, 1:]) + 1
        r[i] = 1 + int((sc[i, negs] > sc[i, 0]).sum())
    hard[k] = r
out['hard_negatives'] = {'median_negatives_kept': float(np.median(ev[:, 1:].sum(1))),
                         'ndcg10': {k: ndcg(v) for k, v in hard.items()},
                         'ci_both_vs_text': E.bootstrap(hard['Text+both'], hard['Text']),
                         'ci_both_vs_raw': E.bootstrap(hard['Text+both'], hard['Text+raw'])}

# 2. random known references
rng = np.random.default_rng(E.SEED + 11)
rq = []
for ix, src, pos, seeds, cands in test:
    refs = graph.indices[graph.indptr[src]:graph.indptr[src + 1]]
    rq.append((ix, src, pos, np.sort(rng.choice(refs, 3, replace=False)).astype(np.int64), cands))
rsr, _ = scores(strict, scsc, sdeg, rq, 'test-random-refs')
rr = ranks_all(rsr, rq, {k: A[v] for k, v in KEY.items()})
out['random_known_refs'] = {'ndcg10': {k: ndcg(v) for k, v in rr.items()}, 'ci_both_vs_text': E.bootstrap(rr['Text+both'], rr['Text']),
                            'ci_both_vs_raw': E.bootstrap(rr['Text+both'], rr['Text+raw'])}

# 3. further question samples, alphas re-tuned on each sample's validation questions
samples = {}
base = E.SEED
for k, sd in enumerate((101, 202, 303)):
    E.SEED = base + sd
    v2, _ = E.select_questions('valid', graph); t2, _ = E.select_questions('test', graph)
    vs2, _ = scores(strict, scsc, sdeg, v2, f'valid-s{sd}'); ts2, _ = scores(strict, scsc, sdeg, t2, f'test-s{sd}')
    a2 = tune(vs2, v2, list(KEY))
    r2 = ranks_all(ts2, t2, a2)
    samples[str(sd)] = {'alphas': a2, 'ndcg10': {k: ndcg(v) for k, v in r2.items()}}
E.SEED = base
samples['main'] = {'alphas': alphas, 'ndcg10': {k: ndcg(rs[k]) for k in ['Text'] + list(KEY)}}
out['question_samples'] = samples
allv = {k: [samples[s]['ndcg10'][k] for s in samples] for k in ['Text'] + list(KEY)}
out['question_samples_summary'] = {k: {'mean': float(np.mean(v)), 'std': float(np.std(v, ddof=1)), 'min': float(min(v)), 'max': float(max(v))} for k, v in allv.items()}
(RES / 'judge_checks.json').write_text(json.dumps(out, indent=1))
print(json.dumps({k: out[k] for k in ('adaptive', 'official_minus_strict', 'hard_negatives', 'random_known_refs', 'question_samples_summary')}, indent=1))
print('DONE judge checks')
