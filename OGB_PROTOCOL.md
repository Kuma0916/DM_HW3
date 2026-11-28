# Frozen OGB citation2 follow-up protocol (written before viewing benchmark results)

Dataset: Stanford OGB `ogbl-citation2`, official version 2 (`citation-v2.zip`,
Last-Modified 2020-12-26). Use the official time split and the 1,000 fixed
negative references per validation/test question. The training graph contains
no held-out validation or test edge. Every model ranks the same 1,001 options.

Task: Given a manuscript paper's 128-dimensional title/abstract representation
and up to three of its known references, rank one withheld reference. The three
known references are chosen by increasing node ID to make their selection fully
deterministic and independent of labels. Evaluate up to 2,000 validation and
2,000 test questions sampled with seed 20261127, provided each has three known
references. Select questions before scoring. Excluded question counts must be
reported. Results on this fixed subset are not OGB leaderboard results.

Features and ranking methods:

1. MostPop: training graph in-degree of the candidate cited paper.
2. Text: cosine similarity of the query and candidate 128-D OGB features.
   Query representation is the mean of the manuscript vector and the three
   seed-reference vectors, unit normalized.
3. Text + raw co-citation: add a normalized `log1p` count of training papers
   citing both the candidate and any of the three seeds.
4. Main (Text + degree-corrected co-citation): the same graph feature, divided
   by the square root of candidate citation degree plus one before query-wise
   normalization. This reduces the preference for papers already cited often.

The main and raw graph method use the same linear fusion rule
`(1-alpha)*text + alpha*graph`. Tune alpha from {0, .05, .1, .2, .4, .6, .8, 1}
on validation NDCG@10, independently for the two graph processing variants.
Do not change it after seeing test results.

Primary metrics: MRR (to match OGB), HR@10, NDCG@10. Report user/query-level
bootstrap 95% intervals for test differences from Text (1,000 resamples).
Long-tail slice: candidates with training citation in-degree <= 2; report
the share and its metrics even if the slice is small. Also compare in-degree
3-20 and >20. Tie-break by node ID. Record total preprocessing and per-query
scoring time. Explainability: derive citation-path examples from training graph
only and inspect at least three cases with actual IDs/titles when available.

Avoiding leakage: use only `edge_index` training edges for popularity and
co-citation; use the provided frozen node features; use validation targets only
for alpha selection; never use test edges or present-day OpenAlex metadata as
model features. OpenAlex lookups, if used, are display-only after evaluation.

Limitations to state: OGB content embeddings were frozen with the 2020
dataset, after the papers were published, so they are not a perfect archival
reconstruction of what an author saw at every earlier moment. They contain
title/abstract content, not future citation counts. The benchmark's labels are
observed citations, not judgments that other candidates are irrelevant.

## Audit addendum after the first test run (2026-11-27)

The official validation and test rows have the **same 86,596 source papers**:
one hidden reference goes to validation and the other to test. The first test
above followed the preregistered official protocol. A second, explicitly
post-hoc robustness check selects 2,000 test rows excluding the 2,000 source
papers selected for validation and uses the original validation-selected alpha
without retuning. It is exploratory and does not replace the first test.
