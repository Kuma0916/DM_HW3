"""Fresh held-out test (audit fix) plus a learned latent-factor baseline.

The final method (Text+both) was designed after looking at test-question failures (05/07), and the source-disjoint
subset had also been scored before. Here every test row whose source paper was used by an earlier script (the 2,000
validation, 2,000 test and 2,000 source-disjoint questions) is removed, and ALL remaining official test rows are
scored once. Alphas of the existing methods are frozen to final.json; nothing is retuned.

New baseline: PureSVD (Cremonesi et al., 2010), a 64-factor truncated SVD of the strict citing x cited matrix; a
candidate's score is the dot product of its factor vector with the sum of the seeds' vectors. It is a learned
collaborative-filtering model over the same strict interactions. Its fusion weight with text is chosen on the
original validation questions with the same grid and rule.

Also: mean +- std over 5 random disjoint folds of the fresh questions. Output: results/strict/fresh_test.json
"""
import time

import numpy as np

import _common as C

CHUNK = 4000
ctx = C.Ctx(svd=True)
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
out = {'excluded_sources': len(used), 'strict_graph_and_svd_build_seconds': ctx.build_seconds}

# tune only the new baseline's alpha on validation
vs, _, _ = C.components(valid, ctx, 'valid')
svd_tune = C.tune(vs, valid, ['Text+SVD'])
alphas = dict(C.FINAL_ALPHAS, svd=svd_tune['svd']['alpha'])
out['alphas'] = alphas
out['svd_validation'] = svd_tune['svd']
out['validation_ndcg10'] = {k: C.E.metrics(v)['ndcg10'] for k, v in C.all_ranks(vs, valid, alphas).items()}
del vs

rows = C.fresh_test_rows(ctx, used)
out['fresh_rows'] = int(len(rows))
print('fresh test rows', len(rows), flush=True)
parts, tds, ev, timing = [], [], [], []
t0 = time.perf_counter()
for i in range(0, len(rows), CHUNK):
    qs = [C.make_question(ctx, 'test', int(ix)) for ix in rows[i:i + CHUNK]]
    s, td, tm = C.components(qs, ctx, f'fresh {i}')
    parts.append(C.all_ranks(s, qs, alphas))
    tds.append(td)
    ev.append(np.c_[s['raw'][:, 0] > 0, s['bc'][:, 0] > 0])
    timing.append(tm)
    print(f'chunk {i // CHUNK + 1}/{-(-len(rows) // CHUNK)} done, {time.perf_counter() - t0:.0f}s', flush=True)
rr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
td = np.concatenate(tds)
ev = np.concatenate(ev)
out['scoring_seconds_total'] = time.perf_counter() - t0
out['ms_per_query'] = {k: float(np.mean([t[k] for t in timing])) for k in timing[0]}
out['fresh'] = C.summarize(rr, td, (('Text+both', 'Text+raw'), ('Text+both', 'Text+SVD'), ('Text+both', 'Text+corrected'),
                                    ('Text+corrected', 'Text+raw')))
out['evidence'] = {'cocitation': float(ev[:, 0].mean()), 'coupling': float(ev[:, 1].mean()),
                   'either': float((ev[:, 0] | ev[:, 1]).mean())}
fold = np.random.default_rng(C.E.SEED + 11).integers(0, 5, len(td))
out['five_fold_ndcg10'] = {k: {'mean': float(np.mean(f := [C.E.metrics(v[fold == j])['ndcg10'] for j in range(5)])),
                               'std': float(np.std(f, ddof=1))} for k, v in rr.items()}
out['five_fold_mrr'] = {k: {'mean': float(np.mean(f := [C.E.metrics(v[fold == j])['mrr'] for j in range(5)])),
                            'std': float(np.std(f, ddof=1))} for k, v in rr.items()}
np.savez_compressed(C.ROOT / 'data/ogb/fresh_ranks.npz', rows=rows, td=td, ev=ev, **{k.replace('+', '_'): v for k, v in rr.items()})
C.save('fresh_test.json', out)
print(C.r4({k: out[k] for k in ('alphas', 'fresh_rows', 'ms_per_query', 'evidence')}))
print(C.r4({k: v['ndcg10'] for k, v in out['fresh']['metrics'].items()}))
print(C.r4(out['fresh']['ndcg_ci_pairs']))
for lab, v in out['fresh']['slices'].items():
    print(lab, v['n'], C.r4({k: x['ndcg10'] for k, x in v['metrics'].items()}), C.r4(v['ndcg_ci_pairs']))
print('DONE fresh test')
