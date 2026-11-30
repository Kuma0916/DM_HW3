"""Failure analysis of co-citation on the VALIDATION questions only (audit fix).

05_failures.py found the motivation for bibliographic coupling on the test questions. This script asks the same
questions on validation, so the design of the final method can be justified without the test set:
  - where does Text+raw rank the withheld reference lower than Text alone?
  - how many of those references have no co-citation path at all (no pre-2019 paper cites both it and a seed)?
  - how many of those have bibliographic coupling evidence instead?
Alpha for raw co-citation is the validation choice of 02_strict_time.py. Output: results/strict/valid_failures.json
"""
import numpy as np

import _common as C

ctx = C.Ctx()
valid, _, _ = C.original_questions(ctx)
s, td, _ = C.components(valid, ctx, 'valid')
a = C.FINAL_ALPHAS['raw']
rt = C.E.ranks(s['text'], valid)
rraw = C.E.ranks(C.FUSE['Text+raw'](s, a), valid)
worse = rraw > rt
cc, bc = s['raw'][:, 0] > 0, s['bc'][:, 0] > 0
out = {'questions': len(valid), 'alpha_raw': a,
       'worse_share': float(worse.mean()), 'worse_n': int(worse.sum()),
       'worse_without_cocitation_path': float((~cc[worse]).mean()),
       'worse_without_path_but_with_coupling': float((bc[worse & ~cc]).mean()),
       'evidence_all': {'cocitation': float(cc.mean()), 'coupling': float(bc.mean()), 'either': float((cc | bc).mean())},
       'by_slice': {}}
for lab, m in C.slices(td):
    out['by_slice'][lab] = {'n': int(m.sum()), 'worse_share': float(worse[m].mean()),
                            'cocitation_evidence': float(cc[m].mean()), 'coupling_evidence': float(bc[m].mean()),
                            'coupling_evidence_when_no_cocitation': float(bc[m & ~cc].mean()) if (m & ~cc).any() else None}
C.save('valid_failures.json', out)
print(C.r4(out))
print('DONE valid failures')
