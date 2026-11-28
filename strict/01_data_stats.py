"""Dataset statistics for Section 3 (ogbl-citation2, official time split), from the training-only graph
cached by the teammate's ogb_experiment.py. Output: results/data_stats.json"""
import json, sys, gzip
from pathlib import Path
import numpy as np, pandas as pd, scipy.sparse as sp, torch
ROOT = Path(__file__).resolve().parents[1]; OGB = ROOT / 'data/ogb'; D = OGB / 'citation-v2'
out = {}
g = sp.load_npz(OGB / 'train_graph.npz').tocsr()
n = g.shape[0]; indeg = np.asarray(g.sum(axis=0)).ravel(); outdeg = np.diff(g.indptr)
out['nodes'] = int(n); out['train_edges'] = int(g.nnz); out['density'] = g.nnz / (n * (n - 1))
out['in_degree'] = {'zero': float((indeg == 0).mean()), 'le2': float((indeg <= 2).mean()), 'median': float(np.median(indeg)), 'max': int(indeg.max())}
s = np.sort(indeg)[::-1]; top = int(np.ceil(0.05 * n))
out['top5pct_share_of_citations'] = float(s[:top].sum() / s.sum())
out['out_degree'] = {'median': float(np.median(outdeg)), 'mean': float(outdeg.mean())}
years = pd.read_csv(D / 'raw/node_year.csv.gz', header=None).iloc[:, 0].to_numpy()
out['node_year'] = {'min': int(years.min()), 'max': int(years.max())}
for part in ('valid', 'test'):
    sp_ = torch.load(D / f'split/time/{part}.pt', map_location='cpu', weights_only=False)
    src = np.asarray(sp_['source_node']); tgt = np.asarray(sp_['target_node'])
    out[part] = {'questions': int(len(src)), 'source_years': {int(k): int(v) for k, v in zip(*np.unique(years[src], return_counts=True))},
                 'target_year_max': int(years[tgt].max()), 'negatives_per_question': int(np.asarray(sp_['target_node_neg']).shape[1])}
train = torch.load(D / 'split/time/train.pt', map_location='cpu', weights_only=False)
ts = np.asarray(train['source_node']); out['train_source_year_max'] = int(years[ts].max())
(ROOT / 'results/strict/data_stats.json').write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
