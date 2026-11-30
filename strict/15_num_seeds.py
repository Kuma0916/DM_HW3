"""User-side cold start and seed choice: how many known references does the method need?

The main protocol gives every method three known references, the three with the lowest node ID. Here the number of
known references is 1, 3 or 5 (lowest node ID), plus 3 chosen at random, on the same questions: sources with at least
5 training references. Validation: the original validation questions that qualify; test: 2,000 qualifying fresh test
rows (13_fresh_test.py). Fusion weights are retuned on validation for every variant. Output: results/strict/num_seeds.json
"""
import numpy as np

import _common as C

N_TEST = 2000
ctx = C.Ctx(svd=True)
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
rng = np.random.default_rng(C.E.SEED + 14)
outdeg = np.diff(ctx.graph.indptr)
src_test, _, _ = C.split('test')
fresh = C.fresh_test_rows(ctx, used)
fresh = fresh[outdeg[src_test[fresh]] >= 5]
test_rows = np.sort(rng.choice(fresh, N_TEST, replace=False))
valid_rows = [q[0] for q in valid if outdeg[q[1]] >= 5]
out = {'valid_questions': len(valid_rows), 'test_questions': N_TEST, 'variants': {}}
names = ['Text+raw', 'Text+corrected', 'Text+coupling', 'Text+both', 'Text+SVD']
for label, k, how in (('1 lowest', 1, 'lowest'), ('3 lowest', 3, 'lowest'), ('5 lowest', 5, 'lowest'), ('3 random', 3, 'random')):
    qrng = np.random.default_rng(C.E.SEED + 140)            # deterministic random seed choice (only used by '3 random')
    vq = [C.make_question(ctx, 'valid', ix, k, how, qrng) for ix in valid_rows]
    tq = [C.make_question(ctx, 'test', int(ix), k, how, qrng) for ix in test_rows]
    vs, _, _ = C.components(vq, ctx, f'{label} valid')
    alphas = {kk: v['alpha'] for kk, v in C.tune(vs, vq, names).items()}
    del vs
    ts, td, _ = C.components(tq, ctx, f'{label} test')
    rr = C.all_ranks(ts, tq, alphas)
    res = C.summarize(rr, td, (('Text+both', 'Text+raw'), ('Text+both', 'Text')))
    res['alphas'] = alphas
    res['evidence'] = {'cocitation': float((ts['raw'][:, 0] > 0).mean()), 'coupling': float((ts['bc'][:, 0] > 0).mean())}
    out['variants'][label] = res
    print(label, alphas, C.r4({kk: v['ndcg10'] for kk, v in res['metrics'].items()}), C.r4(res['ndcg_ci_pairs']),
          C.r4(res['evidence']), flush=True)
C.save('num_seeds.json', out)
print('DONE num seeds')
