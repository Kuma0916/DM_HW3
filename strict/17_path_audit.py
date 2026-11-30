"""Faithfulness audit of the displayed citation-path explanations, and a sheet for a small human rating.

Explanations of the final method (Text+both, alphas of final.json) are sampled from the top-10 lists of 2,000 fresh
test questions (13_fresh_test.py): 25 co-citation reasons ("paper L cites both your reference S and candidate C") and
25 coupling reasons ("your reference S and candidate C both cite paper L"), one reason per (question, candidate),
the linking paper L drawn at random among the valid ones.
Each reason is checked twice, independently of the processed graph the model used:
  1. against the raw OGB edge list (edge.csv.gz) and node years: the two citation edges exist and, for co-citation,
     L was published in 2018 or earlier (the strict rule);
  2. against OpenAlex (looked up by MAG ID after ranking, never a model feature): L's reference list contains S and C
     (co-citation), or S's and C's reference lists both contain L (coupling). Missing OpenAlex records are reported.
The sheet results/strict/path_rating.csv lists titles for members to rate relevance and understandability (1-5).
Output: results/strict/path_audit.json, results/strict/path_rating.csv
"""
import csv
import json
import time
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

import _common as C

E = C.E
N_EACH = 25
ctx = C.Ctx()
valid, test, disjoint = C.original_questions(ctx)
used = {q[1] for q in valid + test + disjoint}
rng = np.random.default_rng(E.SEED + 17)
qs = [C.make_question(ctx, 'test', int(ix)) for ix in np.sort(rng.choice(C.fresh_test_rows(ctx, used), 2000, replace=False))]
s, _, _ = C.components(qs, ctx, 'audit')
fused = C.FUSE['Text+both'](s, C.FINAL_ALPHAS['both'])
top = np.argsort(-fused, axis=1, kind='stable')[:, :10]

strict, scsc = ctx.strict, ctx.scsc
refs = lambda n: strict.indices[strict.indptr[n]:strict.indptr[n + 1]]
citers = lambda n: scsc.indices[scsc.indptr[n]:scsc.indptr[n + 1]]
pool = {'cocitation': [], 'coupling': []}
for qi, (_, src, pos, seeds, cands) in enumerate(qs):
    for rank, j in enumerate(top[qi], 1):
        c = int(cands[j])
        for kind, ok in (('cocitation', s['raw'][qi, j] > 0), ('coupling', s['bc'][qi, j] > 0)):
            if ok:
                pool[kind].append((qi, c, int(j == 0), rank))
reasons = []
for kind in pool:
    for k in rng.choice(len(pool[kind]), N_EACH, replace=False):
        qi, c, is_answer, rank = pool[kind][k]
        _, src, pos, seeds, _ = qs[qi]
        options = []
        for sd in map(int, seeds):
            links = np.intersect1d(citers(sd), citers(c)) if kind == 'cocitation' else np.intersect1d(refs(sd), refs(c))
            options += [(sd, int(l)) for l in links]
        sd, link = options[rng.integers(len(options))]
        reasons.append({'kind': kind, 'question': qi, 'source': int(src), 'seed': sd, 'candidate': c, 'link': link,
                        'is_answer': is_answer, 'top10_rank': rank})

# 1. raw edge list and years
years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
need = set()
for r in reasons:
    pairs = [(r['link'], r['seed']), (r['link'], r['candidate'])] if r['kind'] == 'cocitation' else [(r['seed'], r['link']), (r['candidate'], r['link'])]
    r['edges'] = pairs
    need.update(pairs)
found = set()
for chunk in pd.read_csv(E.DATA / 'raw/edge.csv.gz', header=None, names=['s', 't'], chunksize=5_000_000):
    m = chunk.s.isin({a for a, _ in need}) & chunk.t.isin({b for _, b in need})
    found.update(zip(chunk.s[m].tolist(), chunk.t[m].tolist()))
for r in reasons:
    r['raw_edges_ok'] = all(tuple(p) in found for p in r['edges'])
    r['year_ok'] = bool(years[r['link']] <= C.CUT) if r['kind'] == 'cocitation' else bool(years[r['seed']] <= C.CUT and years[r['candidate']] <= C.CUT)

# 2. OpenAlex, display/audit only
mapping = pd.read_csv(E.DATA / 'mapping/nodeidx2paperid.csv.gz', usecols=['paper id'], dtype=np.int64)['paper id'].to_numpy()
nodes = sorted({n for r in reasons for n in (r['source'], r['seed'], r['candidate'], r['link'])})
mag = {n: int(mapping[n]) for n in nodes}
works = {}
mags = list(mag.values())
for i in range(0, len(mags), 50):
    q = urllib.parse.urlencode({'filter': 'ids.mag:' + '|'.join(map(str, mags[i:i + 50])),
                                'select': 'id,title,publication_year,ids,referenced_works', 'per-page': 100})
    req = urllib.request.Request('https://api.openalex.org/works?' + q, headers={'User-Agent': 'NYCU-DM-HW3/1.0 (academic research)'})
    for w in json.load(urllib.request.urlopen(req, timeout=60))['results']:
        if w.get('ids', {}).get('mag'):
            works[int(w['ids']['mag'])] = w
    time.sleep(0.2)
W = lambda n: works.get(mag[n])
for r in reasons:
    L, S, Cc = W(r['link']), W(r['seed']), W(r['candidate'])
    if r['kind'] == 'cocitation':
        r['openalex'] = 'missing' if not (L and S and Cc) or not L['referenced_works'] else \
            ('confirmed' if S['id'] in L['referenced_works'] and Cc['id'] in L['referenced_works'] else 'not_confirmed')
    else:
        r['openalex'] = 'missing' if not (L and S and Cc) or not S['referenced_works'] or not Cc['referenced_works'] else \
            ('confirmed' if L['id'] in S['referenced_works'] and L['id'] in Cc['referenced_works'] else 'not_confirmed')
    r['titles'] = {k: (W(r[k]) or {}).get('title') for k in ('source', 'seed', 'candidate', 'link')}

summary = {}
for kind in pool:
    rs = [r for r in reasons if r['kind'] == kind]
    oa = [r['openalex'] for r in rs]
    summary[kind] = {'n': len(rs), 'raw_edges_ok': sum(r['raw_edges_ok'] for r in rs), 'year_ok': sum(r['year_ok'] for r in rs),
                     'openalex_confirmed': oa.count('confirmed'), 'openalex_not_confirmed': oa.count('not_confirmed'),
                     'openalex_missing': oa.count('missing'), 'answers_among_sampled': sum(r['is_answer'] for r in rs)}
out = {'questions': len(qs), 'reasons_per_kind': N_EACH, 'pool_sizes': {k: len(v) for k, v in pool.items()},
       'top10_with_any_evidence': float(((s['raw'] > 0) | (s['bc'] > 0))[np.arange(len(qs))[:, None], top].mean()),
       'summary': summary, 'reasons': [{k: v for k, v in r.items() if k != 'edges'} for r in reasons]}
C.save('path_audit.json', out)
with open(C.RES / 'path_rating.csv', 'w', newline='', encoding='utf-8-sig') as fh:
    wr = csv.writer(fh)
    wr.writerow(['id', 'kind', 'manuscript', 'known_reference', 'recommended', 'linking_paper', 'is_answer',
                 'relevance_1to5', 'understandable_1to5', 'rater'])
    for i, r in enumerate(reasons):
        t = r['titles']
        wr.writerow([i, r['kind'], t['source'], t['seed'], t['candidate'], t['link'], r['is_answer'], '', '', ''])
print(json.dumps(C.r4({k: out[k] for k in ('pool_sizes', 'top10_with_any_evidence', 'summary')}), indent=1))
print('DONE path audit')
