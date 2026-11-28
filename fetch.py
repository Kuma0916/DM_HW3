"""Download a fixed OpenAlex sample and metadata for training-period references."""

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
TOPIC = "T10203"
SAMPLE_SIZES = {2021: 250, 2022: 250, 2023: 200, 2024: 200}
REF_LIMIT = 5000
FIELDS = "id,display_name,publication_date,referenced_works,abstract_inverted_index"
REF_FIELDS = "id,display_name,publication_date,abstract_inverted_index"


def request(params):
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "NYCU-HW3-paper-rec-pilot/1.0"}),
                timeout=60,
            ) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 4:
                raise RuntimeError(f"OpenAlex HTTP {exc.code}: {url}") from exc
            time.sleep(max(int(exc.headers.get("Retry-After", "2")), 2 ** attempt))
    raise RuntimeError("OpenAlex request failed")


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def get_year(year, count):
    path = DATA / f"articles_{year}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    records = []
    for page in range(1, (count - 1) // 100 + 2):
        body = request({
            "filter": f"primary_topic.id:{TOPIC},publication_year:{year},type:article,referenced_works_count:>5",
            "sample": count, "seed": 42, "per_page": 100, "page": page, "select": FIELDS,
        })
        records.extend(body["results"])
        print(f"{year}: page {page}, {len(records)}/{count}", flush=True)
    write_json(path, records)
    return records


def main():
    DATA.mkdir(exist_ok=True)
    articles = {year: get_year(year, n) for year, n in SAMPLE_SIZES.items()}
    training = articles[2021] + articles[2022]
    frequencies = Counter(ref for paper in training for ref in set(paper.get("referenced_works") or []))
    ranked = sorted(frequencies, key=lambda ref: (-frequencies[ref], ref))[:REF_LIMIT]
    write_json(DATA / "candidate_ids.json", ranked)
    print(f"training papers={len(training)}, distinct references={len(frequencies)}, candidate IDs={len(ranked)}", flush=True)

    path = DATA / "candidate_metadata.jsonl"
    known = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            known[record["id"]] = record
    todo = [ref for ref in ranked if ref not in known]
    for start in range(0, len(todo), 100):
        ids = [ref.rsplit("/", 1)[-1] for ref in todo[start:start + 100]]
        body = request({
            "filter": "ids.openalex:" + "|".join(ids),
            "per_page": 100, "select": REF_FIELDS,
        })
        with path.open("a", encoding="utf-8") as output:
            for record in body["results"]:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                known[record["id"]] = record
        print(f"candidate metadata: {min(start + 100, len(todo))}/{len(todo)}, found={len(known)}", flush=True)
        time.sleep(0.12)
    print(f"Finished: {len(known)} candidate records", flush=True)


if __name__ == "__main__":
    main()
