# G12 paper recommendation experiment

GitHub repository: https://github.com/Kuma0916/DM_HW3

The main experiment is a frozen, reproducible subset of Stanford OGB
`ogbl-citation2`. The research question is whether draft/seed-paper text and
training-only co-citation paths help rank a hidden reference, especially one
with low training citation degree. See `OGB_PROTOCOL.md` for the protocol and
`results/ogb.json` for all measured results. The earlier OpenAlex pilot remains
in the second half of this README.

## Reproduce the fixed OGB experiment

Download the [official archive](https://ogb.stanford.edu/docs/linkprop/) from
Stanford. It is 2,293,454,318 bytes and its SHA-256 is
`f8502b935ea8f0a7bea5eb130991ca337cd26cad7f231cc9f5546fe076f4be53`.
The zip and extracted dataset are deliberately excluded from Git.

```bash
python3 -m venv .venv
.venv/bin/pip install numpy==2.5.5 scipy==1.18.1 pandas==3.1.1 matplotlib==3.11.2
.venv/bin/pip install torch==2.15.0+cpu --index-url https://download.pytorch.org/whl/cpu
# On this server, keep the multi-GB archive and caches on scratch.
mkdir -p /scratch/pxshao/DM/HW3/paper_rec/ogb
ln -s /scratch/pxshao/DM/HW3/paper_rec/ogb data/ogb
curl -L --fail -o data/ogb/citation-v2.zip https://snap.stanford.edu/ogb/data/linkproppred/citation-v2.zip
sha256sum data/ogb/citation-v2.zip
unzip -q data/ogb/citation-v2.zip -d data/ogb
.venv/bin/python ogb_experiment.py
.venv/bin/python ogb_cases.py
```

`ogb_cases.py` calls OpenAlex only **after** ranking to resolve MAG IDs to
human-readable titles. Titles are never model features. Its output is stored
in `results/ogb_cases.json`. The core experiment is independent of OpenAlex.
`results/ogb_run.log` and `results/ogb_cases_run.log` are local logs. The graph
and normalized features are cached under `data/ogb/` after first execution.
On this server that path is a symlink to
`/scratch/pxshao/DM/HW3/paper_rec/ogb`; on another machine, substitute a
local storage path. The `data/ogb` symlink and its 7.1 GB contents are ignored
by Git.

`plot_ogb.py` recreates experiment figures locally from saved results. Generated
PDFs and non-experiment artifacts are excluded from this repository.

The OGB study is a 2,000-question sample from each official validation and
test split, plus a post-hoc source-disjoint test subset. It is not a leaderboard
submission. Validation and test use different held-out citations from the
same source papers; see the report for the overlap audit. The official 1,000
negative candidates are random unreferenced old papers, not judged irrelevant.
No GPU is needed. Download and first-time preprocessing are excluded from
warm-cache runtime measurements.

## Strict-time analysis (main results of the report)

The official `ogbl-citation2` training graph also holds citations made by other 2019
papers, the year of every validation and test source. The report uses only information
available when a manuscript is written, so co-citation and popularity are rebuilt from
citations made by papers published in 2018 or earlier. Questions, known references,
candidates, features, the alpha grid and the selection rule are those of
`ogb_experiment.py`, whose functions the scripts reuse.

Run after `ogb_experiment.py` has built the caches under `data/ogb/`:

```bash
.venv/bin/python strict/01_data_stats.py      # dataset statistics
.venv/bin/python strict/02_strict_time.py     # alpha on validation, test once
.venv/bin/python strict/03_strict_analysis.py # slices, disjoint test, coverage, cases
.venv/bin/python strict/04_path_by_slice.py   # co-citation path share by citation count
.venv/bin/python strict/05_failures.py        # where co-citation ranks lower than text
.venv/bin/python strict/06_path_gate.py       # path-gated fusion (worse than linear, not used)
.venv/bin/python strict/07_coupling.py        # bibliographic coupling, alpha on validation
.venv/bin/python strict/08_final.py           # all methods in one run: tables, slices, cases
.venv/bin/python strict/09_outdeg_check.py    # sanity check: reference count alone does not explain coupling
.venv/bin/python strict/10_official_all.py    # every method on the official graph, same questions
.venv/bin/python strict/11_judge_checks.py    # robustness: question samples, random known refs, harder negatives, CIs
```

Follow-up checks (shared helpers in `strict/_common.py`; outputs in `results/strict/`):

```bash
.venv/bin/python strict/12_valid_failures.py   # failure analysis on validation only: motivates coupling without the test set
.venv/bin/python strict/13_fresh_test.py       # all 80,695 test rows whose source was never used before, scored once; + PureSVD baseline
.venv/bin/python strict/14_hard_negatives.py   # same questions with same-topic or same-popularity negatives; alphas retuned on validation
.venv/bin/python strict/15_num_seeds.py        # 1 / 3 / 5 known references, and 3 random instead of lowest node ID
.venv/bin/python strict/16_design_sweep.py     # count transform (log1p/sqrt/linear/binary) x evidence weight w, alpha retuned on validation
.venv/bin/python strict/17_path_audit.py       # 50 displayed reasons checked against raw edges and OpenAlex; writes path_rating.csv for human rating
.venv/bin/python strict/18_timing.py           # one unified cost benchmark (build + per-question ms) for every method
```

`17_path_audit.py` and the case scripts call OpenAlex only after ranking, to show titles and to audit reasons.
`results/strict/path_rating.csv` is filled in by team members (relevance and understandability, 1-5).

`05_failures.py` and `07_coupling.py` looked at test questions while designing the combined method, so the
fresh test of `13_fresh_test.py` (alphas frozen to `final.json`) is the clean estimate of the final method.

Co-citation and bibliographic coupling are both computed from the strict graph; the report's final method averages
them and fuses the result with text. Outputs are in `results/strict/`. `03_strict_analysis.py` calls OpenAlex only after
ranking, to show paper titles in the case study.

## Earlier OpenAlex pilot

Research question: Given a draft manuscript and three seed references, does
co-citation information help rank another relevant reference, particularly one
with few earlier citations?

The pilot uses a reproducible random sample of OpenAlex articles whose primary
topic is `T10203` (Recommender Systems and Techniques). Publication year 2021–22
is the training period, 2023 is validation, and 2024 is the one-time test.
Only citations from sampled training articles form the co-citation graph and
popularity counts. Titles and abstracts of reference candidates are fetched
separately. OpenAlex's current metadata is not a historical snapshot; see the
limitations in the generated report before treating this as a final result.

Run with Python 3 standard library:

```bash
python3 fetch.py
python3 evaluate.py
```

The first command downloads sample articles and candidate metadata. The second
freezes the evaluation questions, tunes one fusion weight on validation, runs
the test once, and writes `results/pilot.json` and `results/pilot.md`.

Sources: https://help.openalex.org/data/works/ and
https://help.openalex.org/api/paging/ . OpenAlex API calls without a key have a
shared daily budget. The scripts stop on HTTP errors and can be resumed.
