"""Shared helpers for the follow-up experiments (strict/12-15).

Everything reuses ogb_experiment.py (features, question format, co-citation scoring, ranks, metrics, bootstrap) and
the strict-time graph of 02/08 (citations made by papers published in 2018 or earlier).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import ogb_experiment as E  # noqa: E402

RES = ROOT / 'results/strict'
CUT = 2018
FINAL_ALPHAS = json.loads((RES / 'final.json').read_text(encoding='utf-8'))['alphas']
SLICE_NAMES = ('degree_0_2', 'degree_3_20', 'degree_gt_20')


def slices(td):
    return [('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20)]


class Ctx:
    """Features, full training graph (only for the source's known references) and the strict graph."""

    def __init__(self, svd=False):
        t = time.perf_counter()
        self.feat = E.load_features()
        self.graph, _ = E.load_graph()
        years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
        coo = self.graph.tocoo()
        keep = years[coo.row] <= CUT
        self.strict = sp.csr_matrix((np.ones(keep.sum(), np.float32), (coo.row[keep], coo.col[keep])),
                                    shape=self.graph.shape)
        self.scsc = self.strict.tocsc()
        self.degree = np.diff(self.scsc.indptr).astype(np.int32)
        self.n = self.graph.shape[0]
        self.svd = load_svd(self.strict) if svd else None
        self.build_seconds = time.perf_counter() - t


# ---------- splits and questions ----------
_SPLITS = {}


def split(part):
    if part not in _SPLITS:
        d = torch.load(E.DATA / f'split/time/{part}.pt', map_location='cpu', weights_only=False)
        _SPLITS[part] = (np.asarray(d['source_node']), np.asarray(d['target_node']), np.asarray(d['target_node_neg']))
    return _SPLITS[part]


def original_questions(ctx):
    """The three question sets the earlier scripts already used (and therefore looked at)."""
    valid, _ = E.select_questions('valid', ctx.graph)
    test, _ = E.select_questions('test', ctx.graph)
    disjoint, _ = E.select_questions('test', ctx.graph, {q[1] for q in valid})
    return valid, test, disjoint


def known_refs(ctx, src):
    return np.sort(ctx.graph.indices[ctx.graph.indptr[src]:ctx.graph.indptr[src + 1]])


def pick_seeds(ctx, src, k=3, how='lowest', rng=None):
    refs = known_refs(ctx, src)
    if how == 'lowest':
        return refs[:k].astype(np.int64)
    return np.sort(rng.choice(refs, k, replace=False)).astype(np.int64)


def make_question(ctx, part, ix, k=3, how='lowest', rng=None, candidates=None):
    source, target, neg = split(part)
    src, pos = int(source[ix]), int(target[ix])
    seeds = pick_seeds(ctx, src, k, how, rng)
    cands = np.r_[pos, neg[ix]].astype(np.int64) if candidates is None else np.r_[pos, candidates].astype(np.int64)
    return (int(ix), src, pos, seeds, cands)


def fresh_test_rows(ctx, used_sources):
    """Test rows whose source paper was not used by any earlier script."""
    source, _, _ = split('test')
    rows = np.flatnonzero(~np.isin(source, np.fromiter(used_sources, np.int64)))
    return rows


# ---------- extra scores ----------
def coupling(questions, strict):
    """Bibliographic coupling, as in 07/08: log1p(shared references with the seeds), max-normalised per question."""
    b = np.empty((len(questions), 1001), np.float32)
    dur = []
    for qi, (_, _, _, seeds, cands) in enumerate(questions):
        t = time.perf_counter()
        v = np.asarray(strict[np.asarray(seeds, np.int64)].sum(axis=0)).ravel()
        cnt = np.asarray(strict[np.asarray(cands, np.int64)] @ v).ravel()
        row = np.log1p(cnt)
        b[qi] = row / max(float(row.max()), 1e-12)
        dur.append(time.perf_counter() - t)
    return b, dur


def load_svd(strict, k=64):
    """PureSVD item factors of the strict citing x cited matrix (Cremonesi et al., 2010). Cached."""
    cache = ROOT / f'data/ogb/strict_svd{k}.npy'
    if not cache.exists():
        from sklearn.utils.extmath import randomized_svd
        t = time.perf_counter()
        _, s, vt = randomized_svd(strict, n_components=k, n_iter=4, random_state=0)
        np.save(cache, vt.T.astype(np.float32))
        print(f'PureSVD k={k}: {time.perf_counter() - t:.1f}s, top singular values {np.round(s[:3], 1)}', flush=True)
    return np.load(cache)


def svd_scores(questions, V):
    out = np.empty((len(questions), 1001), np.float32)
    for qi, (_, _, _, seeds, cands) in enumerate(questions):
        row = V[cands] @ V[seeds].sum(axis=0)
        out[qi] = row / max(float(np.abs(row).max()), 1e-12)
    return out


def components(questions, ctx, label):
    s, td, dur = E.get_scores(questions, ctx.feat, ctx.strict, ctx.scsc, ctx.degree, label)
    s['bc'], dbc = coupling(questions, ctx.strict)
    if ctx.svd is not None:
        s['svd'] = svd_scores(questions, ctx.svd)
    return s, td, {'cocitation_ms': 1000 * float(np.mean(dur)), 'coupling_ms': 1000 * float(np.mean(dbc))}


# ---------- methods ----------
FUSE = {
    'Text+raw': lambda s, a: (1 - a) * s['text'] + a * s['raw'],
    'Text+corrected': lambda s, a: (1 - a) * s['text'] + a * s['corrected'],
    'Text+coupling': lambda s, a: (1 - a) * s['text'] + a * s['bc'],
    'Text+both': lambda s, a: (1 - a) * s['text'] + a * (s['raw'] + s['bc']) / 2,
    'Text+SVD': lambda s, a: (1 - a) * s['text'] + a * s['svd'],
}
ALPHA_KEY = {'Text+raw': 'raw', 'Text+corrected': 'corrected', 'Text+coupling': 'coupling', 'Text+both': 'both',
             'Text+SVD': 'svd'}


def tune(s, questions, names):
    """alpha per fused method by validation NDCG@10; first best in grid order, as in ogb_experiment.py."""
    out = {}
    for name in names:
        curve = {str(a): E.metrics(E.ranks(FUSE[name](s, a), questions))['ndcg10'] for a in E.ALPHAS}
        out[ALPHA_KEY[name]] = {'alpha': max(E.ALPHAS, key=lambda a: curve[str(a)]), 'validation_ndcg10': curve}
    return out


def all_ranks(s, questions, alphas):
    rr = {'MostPop': E.ranks(s['pop'], questions), 'Text': E.ranks(s['text'], questions)}
    if 'svd' in s:
        rr['SVD'] = E.ranks(s['svd'], questions)
    for name, key in ALPHA_KEY.items():
        if key in alphas and (key != 'svd' or 'svd' in s):
            rr[name] = E.ranks(FUSE[name](s, alphas[key]), questions)
    return rr


def summarize(rr, td, extra_ci=(('Text+both', 'Text+raw'),)):
    out = {'n': int(len(td)), 'metrics': {k: E.metrics(v) for k, v in rr.items()},
           'ndcg_ci_vs_text': {k: E.bootstrap(v, rr['Text']) for k, v in rr.items() if k != 'Text'},
           'ndcg_ci_pairs': {f'{a} - {b}': E.bootstrap(rr[a], rr[b]) for a, b in extra_ci if a in rr and b in rr},
           'slices': {}}
    for lab, m in slices(td):
        out['slices'][lab] = {'n': int(m.sum()), 'metrics': {k: E.metrics(v[m]) for k, v in rr.items()},
                              'ndcg_ci_pairs': {f'{a} - {b}': E.bootstrap(rr[a][m], rr[b][m])
                                                for a, b in extra_ci if a in rr and b in rr}}
    return out


def r4(o):
    if isinstance(o, dict):
        return {k: r4(v) for k, v in o.items()}
    if isinstance(o, list):
        return [r4(v) for v in o]
    return round(o, 4) if isinstance(o, float) else o


def save(name, obj):
    (RES / name).write_text(json.dumps(obj, indent=1, ensure_ascii=False), encoding='utf-8')
