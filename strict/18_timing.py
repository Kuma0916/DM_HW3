"""One unified cost benchmark for every method, on one machine in one run (the judge found the report's timings came
from different runs). Build costs: strict graph and PureSVD factors. Inference: median over 3 repeats of the mean
milliseconds per question to score all 1,001 candidates of 2,000 fresh test questions (13_fresh_test.py), per component.
Caches (features, training graph) are warm; download and first-time CSV parsing are excluded and reported separately.
Output: results/strict/timing.json
"""
import os
import platform
import time

import numpy as np

import _common as C

E = C.E
out = {'machine': {'platform': platform.platform(), 'processor': platform.processor(), 'cpus': os.cpu_count()}}
t = time.perf_counter()
ctx = C.Ctx()
out['build_seconds'] = {'load_features_graph_and_strict_graph': time.perf_counter() - t}
svd_cache = C.ROOT / 'data/ogb/strict_svd64.npy'
if svd_cache.exists():
    svd_cache.unlink()
t = time.perf_counter()
ctx.svd = C.load_svd(ctx.strict)
out['build_seconds']['pure_svd_64'] = time.perf_counter() - t
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
rng = np.random.default_rng(E.SEED + 18)
qs = [C.make_question(ctx, 'test', int(ix)) for ix in np.sort(rng.choice(C.fresh_test_rows(ctx, used), 2000, replace=False))]


def text_only(qs):
    for _, src, _, seeds, cands in qs:
        qv = np.asarray(ctx.feat[src]) + np.asarray(ctx.feat[seeds]).sum(0)
        np.asarray(ctx.feat[cands]) @ (qv / max(np.linalg.norm(qv), 1e-12))


def popularity(qs):
    for q in qs:
        ctx.degree[q[4]].astype(np.float32)


jobs = {'MostPop': popularity, 'text': text_only,
        'text_and_cocitation': lambda q: E.get_scores(q, ctx.feat, ctx.strict, ctx.scsc, ctx.degree, 'timing'),
        'coupling': lambda q: C.coupling(q, ctx.strict),
        'pure_svd': lambda q: C.svd_scores(q, ctx.svd)}
res = {}
for name, f in jobs.items():
    reps = []
    for _ in range(3):
        t = time.perf_counter()
        f(qs)
        reps.append(1000 * (time.perf_counter() - t) / len(qs))
    res[name] = {'ms_per_question_median': float(np.median(reps)), 'repeats': reps}
res['cocitation_only'] = {'ms_per_question_median': res['text_and_cocitation']['ms_per_question_median'] - res['text']['ms_per_question_median']}
res['final_method_total'] = {'ms_per_question_median': res['text_and_cocitation']['ms_per_question_median'] + res['coupling']['ms_per_question_median']}
out['inference'] = res
C.save('timing.json', out)
print(C.r4(out))
print('DONE timing')
