"""Evaluate frozen paper-reference questions with only Python standard library."""

import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
SEED = 20261127
STOP = set("a an and are as at be by can for from has have in into is it its of on or our over the their these this to using via we with without".split())
TOKEN = re.compile(r"[a-z][a-z0-9-]{2,}")


def read_json(name):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def abstract(record):
    inverted = record.get("abstract_inverted_index") or {}
    if not inverted:
        return ""
    length = 1 + max(pos for positions in inverted.values() for pos in positions)
    words = [""] * min(length, 1000)
    for word, positions in inverted.items():
        for pos in positions:
            if pos < len(words):
                words[pos] = word
    return " ".join(words)


def tokens(text):
    return [word for word in TOKEN.findall(text.lower()) if word not in STOP]


class Tfidf:
    def __init__(self, texts):
        self.docs = {key: Counter(tokens(text)) for key, text in texts.items()}
        df = Counter(word for counts in self.docs.values() for word in counts)
        self.idf = {word: math.log((len(texts) + 1) / (freq + 1)) + 1 for word, freq in df.items()}
        self.vectors = {key: self.vector_counts(counts) for key, counts in self.docs.items()}

    def vector_counts(self, counts):
        weighted = {word: (1 + math.log(freq)) * self.idf[word]
                    for word, freq in counts.items() if word in self.idf}
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        return {word: value / norm for word, value in weighted.items()} if norm else {}

    def query(self, text):
        return self.vector_counts(Counter(tokens(text)))

    @staticmethod
    def score(left, right):
        return sum(value * right.get(word, 0) for word, value in left.items())


def build_questions(papers, candidates, popularity, label):
    questions = []
    excluded = Counter()
    for paper in papers:
        published = paper.get("publication_date") or ""
        eligible = sorted({ref for ref in paper.get("referenced_works") or []
                           if ref in candidates and candidates[ref].get("publication_date")
                           and candidates[ref]["publication_date"] < published})
        if len(eligible) < 4:
            excluded["fewer_than_four_eligible_references"] += 1
            continue
        rng = random.Random(int.from_bytes(hashlib.sha256((str(SEED) + paper["id"]).encode()).digest()[:8], "big"))
        positive = rng.choice(eligible)
        seeds = rng.sample([ref for ref in eligible if ref != positive], 3)
        possible = [ref for ref, item in candidates.items()
                    if item.get("publication_date") and item["publication_date"] < published
                    and ref not in set(paper.get("referenced_works") or [])]
        if len(possible) < 99:
            excluded["fewer_than_99_negatives"] += 1
            continue
        possible.sort(key=lambda ref: (-popularity[ref], ref))
        top = possible[:max(99, len(possible) // 5)]
        hard = rng.sample(top, 49)
        easy = rng.sample([ref for ref in possible if ref not in set(hard)], 50)
        choice = [positive] + hard + easy
        rng.shuffle(choice)
        questions.append({"paper_id": paper["id"], "paper_title": paper.get("display_name") or "",
                          "paper_abstract": abstract(paper), "date": published,
                          "target": positive, "seeds": seeds, "candidates": choice,
                          "target_train_citations": popularity[positive], "split": label})
    return questions, excluded


def rank(score, candidates, target):
    ordered = sorted(candidates, key=lambda ref: (-score[ref], ref))
    return ordered.index(target) + 1


def main():
    start = time.perf_counter()
    RESULTS.mkdir(exist_ok=True)
    papers = {year: read_json(f"articles_{year}.json") for year in (2021, 2022, 2023, 2024)}
    candidate_ids = set(read_json("candidate_ids.json"))
    candidates = {}
    for line in (DATA / "candidate_metadata.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if (item["id"] in candidate_ids and item.get("display_name")
                and item.get("publication_date") and item["publication_date"] <= "2022-12-31"):
            candidates[item["id"]] = item
    train = papers[2021] + papers[2022]
    popularity = Counter(ref for paper in train for ref in set(paper.get("referenced_works") or [])
                         if ref in candidates and candidates[ref]["publication_date"] < paper["publication_date"])
    cocite = defaultdict(Counter)
    for paper in train:
        refs = [ref for ref in set(paper.get("referenced_works") or []) & candidates.keys()
                if candidates[ref]["publication_date"] < paper["publication_date"]]
        if len(refs) > 200:
            continue  # Large bibliographies can dominate a small pilot graph.
        for ref in refs:
            cocite[ref].update(other for other in refs if other != ref)

    text = {ref: item["display_name"] + " " + abstract(item) for ref, item in candidates.items()}
    tfidf = Tfidf(text)
    questions = {}
    exclusions = {}
    for year, name in ((2023, "validation"), (2024, "test")):
        questions[name], exclusions[name] = build_questions(papers[year], candidates, popularity, name)
    if not questions["validation"] or not questions["test"]:
        raise RuntimeError("Not enough eligible questions; enlarge the training reference catalog")

    def score_question(question):
        qtext = question["paper_title"] + " " + question["paper_abstract"]
        qtext += " " + " ".join(candidates[ref]["display_name"] for ref in question["seeds"])
        qvec = tfidf.query(qtext)
        lexical = {ref: tfidf.score(qvec, tfidf.vectors[ref]) for ref in question["candidates"]}
        graph = {ref: sum(math.log1p(cocite[seed][ref]) for seed in question["seeds"])
                 for ref in question["candidates"]}
        maximum = max(graph.values()) or 1
        graph = {ref: value / maximum for ref, value in graph.items()}
        pop = {ref: popularity[ref] for ref in question["candidates"]}
        return lexical, graph, pop

    scored = {split: [(q, *score_question(q)) for q in qs] for split, qs in questions.items()}
    alphas = (0, 0.1, 0.25, 0.5, 0.75, 1.0)

    def fuse(lexical, graph, alpha):
        return {ref: (1 - alpha) * lexical[ref] + alpha * graph[ref] for ref in lexical}

    def metrics(ranks):
        n = len(ranks)
        return {"n": n, "HR@10": sum(r <= 10 for r in ranks) / n,
                "NDCG@10": sum(1 / math.log2(r + 1) for r in ranks if r <= 10) / n,
                "MRR@10": sum(1 / r for r in ranks if r <= 10) / n}

    validation = {}
    for alpha in alphas:
        ranks = [rank(fuse(lex, graph, alpha), q["candidates"], q["target"])
                 for q, lex, graph, _ in scored["validation"]]
        validation[str(alpha)] = metrics(ranks)
    chosen = max(alphas, key=lambda a: (validation[str(a)]["NDCG@10"], -a))

    by_method = {name: [] for name in ("MostPop", "Text TF-IDF", "Text + co-citation")}
    cases = []
    for q, lex, graph, pop in scored["test"]:
        ranks = {"MostPop": rank(pop, q["candidates"], q["target"]),
                 "Text TF-IDF": rank(lex, q["candidates"], q["target"]),
                 "Text + co-citation": rank(fuse(lex, graph, chosen), q["candidates"], q["target"])}
        for method, value in ranks.items():
            by_method[method].append(value)
        cases.append({"paper": q["paper_title"], "paper_id": q["paper_id"],
                      "target": candidates[q["target"]]["display_name"], "target_id": q["target"],
                      "seeds": [candidates[ref]["display_name"] for ref in q["seeds"]],
                      "train_citations": q["target_train_citations"], "ranks": ranks})

    rng = random.Random(SEED)
    differences = []
    for _ in range(1000):
        ix = [rng.randrange(len(cases)) for _ in cases]
        gain = sum((1 / math.log2(by_method["Text + co-citation"][i] + 1)
                    if by_method["Text + co-citation"][i] <= 10 else 0) -
                   (1 / math.log2(by_method["Text TF-IDF"][i] + 1)
                    if by_method["Text TF-IDF"][i] <= 10 else 0) for i in ix) / len(ix)
        differences.append(gain)
    differences.sort()
    tail = [i for i, case in enumerate(cases) if case["train_citations"] <= 2]
    slices = {"long_tail_le2_train_citations": {
        name: metrics([ranks[i] for i in tail]) if tail else None for name, ranks in by_method.items()}}
    summary = {
        "run_date": date.today().isoformat(), "source": "OpenAlex API", "topic": "T10203",
        "sample_sizes": {year: len(rows) for year, rows in papers.items()},
        "candidate_pool": len(candidates), "questions": {name: len(rows) for name, rows in questions.items()},
        "excluded": {name: dict(counts) for name, counts in exclusions.items()},
        "alpha_validation": validation, "chosen_alpha": chosen,
        "test": {name: metrics(ranks) for name, ranks in by_method.items()},
        "test_tail": slices, "ndcg_gain_95ci_vs_text": [differences[24], differences[975]],
        "co_citation_pair_count": sum(map(len, cocite.values())),
        "candidate_abstract_rate": sum(bool(abstract(item)) for item in candidates.values()) / len(candidates),
        "runtime_seconds": round(time.perf_counter() - start, 2),
        "cases": cases,
    }
    (RESULTS / "pilot.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# 論文推薦試跑結果", "", f"執行日期：{summary['run_date']}。OpenAlex 主題 T10203（Recommender Systems and Techniques）。",
             f"抽樣篇數：{summary['sample_sizes']}；候選文獻 {len(candidates)} 篇；validation {len(questions['validation'])} 題，test {len(cases)} 題。",
             f"Validation 選出的圖文融合權重 α={chosen}（α=0 為純文字）。", "",
             "| 方法 | HR@10 | NDCG@10 | MRR@10 |", "|---|---:|---:|---:|"]
    for name, values in summary["test"].items():
        lines.append(f"| {name} | {values['HR@10']:.3f} | {values['NDCG@10']:.3f} | {values['MRR@10']:.3f} |")
    lo, hi = summary["ndcg_gain_95ci_vs_text"]
    lines += ["", f"主方法相對純文字的 NDCG@10 差距：{summary['test']['Text + co-citation']['NDCG@10'] - summary['test']['Text TF-IDF']['NDCG@10']:+.3f}；user/query 層級 bootstrap 95% CI [{lo:+.3f}, {hi:+.3f}]。",
              f"低引用目標（訓練樣本中被引 ≤2 次）共 {len(tail)} 題。", "", "## 案例", ""]
    ordered = sorted(cases, key=lambda item: item["ranks"]["Text TF-IDF"] - item["ranks"]["Text + co-citation"])
    selected = [ordered[-1], ordered[0]] if len(ordered) >= 2 else ordered
    for case in selected:
        lines.append(f"- 新稿〈{case['paper']}〉，隱藏引用〈{case['target']}〉；訓練期被引 {case['train_citations']} 次；文字排名 {case['ranks']['Text TF-IDF']}，圖文排名 {case['ranks']['Text + co-citation']}。")
    lines += ["", "## 限制", "", "OpenAlex 的目前版本不是各歷史年份的快照；舊論文的標題、摘要與引用連結可能事後更正。主題分類也可能事後更新。候選池僅由抽樣訓練論文引用的文獻構成，測試只含池內且至少有四篇可用引用的文章。評估指標測量能否找回論文實際引用，不能證明文獻本身品質或研究者滿意度。"]
    (RESULTS / "pilot.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:14]), flush=True)


if __name__ == "__main__":
    main()
