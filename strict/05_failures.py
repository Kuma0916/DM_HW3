"""Where co-citation hurts under the strict-time setting: share of test questions in which the withheld reference
ranks lower with co-citation than with text alone, by its pre-2019 citation count, and the share of those questions
whose reference has no co-citation path. Output: results/failures.json"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); import ogb_experiment as E
A = {m: json.loads((ROOT / 'results/strict/strict_time.json').read_text())['tuning'][m]['alpha'] for m in ('raw', 'corrected')}
feat = E.load_features(); graph, csc = E.load_graph(); years = pd.read_csv(E.DATA / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
coo = graph.tocoo(); k = years[coo.row] <= 2018
strict = sp.csr_matrix((coo.data[k], (coo.row[k], coo.col[k])), shape=graph.shape); scsc = strict.tocsc(); deg = np.diff(scsc.indptr).astype(np.int32)
test, _ = E.select_questions('test', graph)
s, td, _ = E.get_scores(test, feat, strict, scsc, deg, 'test')
rt = E.ranks(s['text'], test); has = s['raw'][:, 0] > 0
out = {}
for m in ('raw', 'corrected'):
    r = E.ranks((1 - A[m]) * s['text'] + A[m] * s[m], test); worse = r > rt
    out[m] = {'worse_share_all': float(worse.mean()), 'worse_n': int(worse.sum()),
              'worse_without_path_share': float((~has[worse]).mean()),
              'by_slice': {lab: float(worse[msk].mean()) for lab, msk in (('degree_0_2', td <= 2), ('degree_3_20', (td >= 3) & (td <= 20)), ('degree_gt_20', td > 20))}}
(ROOT / 'results/strict/failures.json').write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
