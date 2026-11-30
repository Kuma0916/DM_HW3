"""Harder candidate sets: are the graph gains an artefact of random official negatives?

The official 1,000 negatives are random papers from the whole graph, mostly from other fields, so they are easy to
separate. Two harder candidate sets keep the same questions (same source, seeds and withheld reference) and replace
only the 1,000 negatives:
  topic:      1,000 papers sampled from the 10,000 nearest neighbours of the Text query vector (same subfield)
  popularity: 1,000 papers with the same pre-2019 citation-count bin as the withheld reference (MostPop is then
              uninformative, and raw co-citation can no longer profit from popularity alone)
Excluded from negatives: the source paper and every reference it is known to make (training references and its
validation and test targets), so no actually cited paper is labelled negative.
All fusion weights are retuned on the original 2,000 validation questions with the same hard construction; the test
questions are 2,000 rows sampled from the fresh test rows of 13_fresh_test.py. Output: results/strict/hard_negatives.json
"""
import numpy as np
import torch

import _common as C

N_NEG, POOL, N_TEST = 1000, 10000, 2000
BINS = np.array([0, 1, 2, 3, 6, 11, 21, 51, 101, 501])          # left edges of citation-count bins
ctx = C.Ctx(svd=True)
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
rng = np.random.default_rng(C.E.SEED + 13)
test_rows = np.sort(rng.choice(C.fresh_test_rows(ctx, used), N_TEST, replace=False))

# all references a source is known to make (train + validation target + test target)
targets = {}
for part in ('valid', 'test'):
    src, tgt, _ = C.split(part)
    for a, b in zip(src, tgt):
        targets.setdefault(int(a), []).append(int(b))


def exclusions(src):
    return np.r_[C.known_refs(ctx, src), targets.get(src, []), src]


DEV, DT = ('cuda', torch.float16) if torch.cuda.is_available() else ('cpu', torch.float32)   # GPU optional
feat_gpu = torch.from_numpy(np.ascontiguousarray(ctx.feat)).to(DEV, DT)


def topic_negatives(qs):
    out = []
    for i in range(0, len(qs), 64):
        batch = qs[i:i + 64]
        qv = np.stack([(np.asarray(ctx.feat[q[1]]) + np.asarray(ctx.feat[q[3]]).sum(0)) for q in batch])
        qv /= np.linalg.norm(qv, axis=1, keepdims=True)
        top = torch.topk(torch.from_numpy(qv).to(DEV, DT) @ feat_gpu.T, POOL + 600, dim=1).indices.cpu().numpy()
        for q, cand in zip(batch, top):
            pool = cand[~np.isin(cand, exclusions(q[1]))][:POOL]
            out.append(rng.choice(pool, N_NEG, replace=False))
    return out


deg_bin = np.searchsorted(BINS, ctx.degree, side='right') - 1
bin_nodes = [np.flatnonzero(deg_bin == b) for b in range(len(BINS))]


def popularity_negatives(qs):
    out = []
    for q in qs:
        nodes = bin_nodes[deg_bin[q[2]]]
        draw = rng.choice(nodes, min(len(nodes), N_NEG + 500), replace=False)
        draw = draw[~np.isin(draw, exclusions(q[1]))]
        assert len(draw) >= N_NEG, (q, len(nodes))
        out.append(draw[:N_NEG])
    return out


def rebuild(qs, negs):
    return [(q[0], q[1], q[2], q[3], np.r_[q[2], n].astype(np.int64)) for q, n in zip(qs, negs)]


test_q = [C.make_question(ctx, 'test', int(ix)) for ix in test_rows]
out = {'test_rows_sampled_from_fresh': N_TEST, 'negatives': N_NEG, 'topic_pool': POOL,
       'popularity_bins_left_edges': BINS.tolist()}
names = ['Text+raw', 'Text+corrected', 'Text+coupling', 'Text+both', 'Text+SVD']
for kind, maker in (('official', None), ('topic', topic_negatives), ('popularity', popularity_negatives)):
    vq = valid if maker is None else rebuild(valid, maker(valid))
    tq = test_q if maker is None else rebuild(test_q, maker(test_q))
    vs, _, _ = C.components(vq, ctx, f'{kind} valid')
    tun = C.tune(vs, vq, names)
    alphas = {k: v['alpha'] for k, v in tun.items()}
    del vs
    ts, td, _ = C.components(tq, ctx, f'{kind} test')
    rr = C.all_ranks(ts, tq, alphas)
    res = C.summarize(rr, td, (('Text+both', 'Text+raw'), ('Text+both', 'Text+SVD'), ('Text+raw', 'Text')))
    res['alphas'] = alphas
    res['mean_text_cosine_of_negatives'] = float(ts['text'][:, 1:].mean())
    res['mean_text_cosine_of_answer'] = float(ts['text'][:, 0].mean())
    res['evidence_answer_vs_negatives'] = {'cocitation': [float((ts['raw'][:, 0] > 0).mean()), float((ts['raw'][:, 1:] > 0).mean())],
                                           'coupling': [float((ts['bc'][:, 0] > 0).mean()), float((ts['bc'][:, 1:] > 0).mean())]}
    out[kind] = res
    print(kind, alphas, C.r4({k: v['ndcg10'] for k, v in res['metrics'].items()}), C.r4(res['ndcg_ci_pairs']), flush=True)
    for lab, v in res['slices'].items():
        print('  ', lab, v['n'], C.r4({k: x['ndcg10'] for k, x in v['metrics'].items()}))
C.save('hard_negatives.json', out)
print('DONE hard negatives')
