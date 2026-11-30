"""Sensitivity of two design defaults the judge asked about: the count transform and the equal-weight average.

Graph evidence of the final method is g = T(co-citation count) and b = T(coupling count), each divided by its maximum
over the question's candidates, combined as (1 - w) g + w b and fused with text by (1 - a) text + a graph.
The final method uses T = log1p and w = 0.5. Here T in {log1p, sqrt, linear, binary} and w in {0, .25, .5, .75, 1};
a is retuned on the original 2,000 validation questions for every (T, w), as in ogb_experiment.py.
Validation NDCG@10 is the design evidence; each setting is also scored on 2,000 fresh test rows (13_fresh_test.py)
only to show the validation ranking carries over. Output: results/strict/design_sweep.json
"""
import numpy as np

import _common as C

E = C.E
ctx = C.Ctx()
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
rng = np.random.default_rng(E.SEED + 16)
test_q = [C.make_question(ctx, 'test', int(ix)) for ix in np.sort(rng.choice(C.fresh_test_rows(ctx, used), 2000, replace=False))]


def raw_counts(qs):
    """text cosine, co-citation count and coupling count for every candidate (no transform, no normalisation)."""
    text = np.empty((len(qs), 1001), np.float32)
    cc = np.zeros_like(text)
    cache = {}
    for qi, (_, src, _, seeds, cands) in enumerate(qs):
        qv = np.asarray(ctx.feat[src]) + np.asarray(ctx.feat[seeds]).sum(0)
        text[qi] = np.asarray(ctx.feat[cands]) @ (qv / max(np.linalg.norm(qv), 1e-12))
        for sd in map(int, seeds):
            if sd not in cache:
                cache[sd] = E.cocitation_for_seed(sd, ctx.scsc, ctx.strict)
            ids, vals = cache[sd]
            if len(ids):
                cc[qi] += E.lookup(ids, vals, cands)
    bc = np.empty_like(text)
    for qi, (_, _, _, seeds, cands) in enumerate(qs):
        v = np.asarray(ctx.strict[np.asarray(seeds, np.int64)].sum(axis=0)).ravel()
        bc[qi] = np.asarray(ctx.strict[np.asarray(cands, np.int64)] @ v).ravel()
    return text, cc, bc


T = {'log1p': np.log1p, 'sqrt': np.sqrt, 'linear': lambda x: x, 'binary': lambda x: (x > 0).astype(np.float32)}
W = [0, 0.25, 0.5, 0.75, 1.0]
norm = lambda x: x / np.maximum(x.max(axis=1, keepdims=True), 1e-12)
vt, vcc, vbc = raw_counts(valid)
tt, tcc, tbc = raw_counts(test_q)
out = {'grid': {}, 'final_setting': 'log1p, w=0.5'}
best = None
rank_store = {}
for tn, f in T.items():
    vg, vb, tg, tb = norm(f(vcc)), norm(f(vbc)), norm(f(tcc)), norm(f(tbc))
    for w in W:
        vgraph, tgraph = (1 - w) * vg + w * vb, (1 - w) * tg + w * tb
        curve = {a: E.metrics(E.ranks((1 - a) * vt + a * vgraph, valid))['ndcg10'] for a in E.ALPHAS}
        a = max(E.ALPHAS, key=lambda x: curve[x])
        r = E.ranks((1 - a) * tt + a * tgraph, test_q)
        key = f'{tn}, w={w}'
        rank_store[key] = r
        out['grid'][key] = {'alpha': a, 'valid_ndcg10': curve[a], 'test_ndcg10': E.metrics(r)['ndcg10']}
        if best is None or curve[a] > out['grid'][best]['valid_ndcg10']:
            best = key
        print(key, C.r4(out['grid'][key]), flush=True)
out['validation_choice'] = best
out['ci_validation_choice_minus_final'] = E.bootstrap(rank_store[best], rank_store['log1p, w=0.5'])
out['text_only_test_ndcg10'] = E.metrics(E.ranks(tt, test_q))['ndcg10']
C.save('design_sweep.json', out)
print('validation picks', best, 'CI vs final', C.r4(out['ci_validation_choice_minus_final']))
print('DONE design sweep')
