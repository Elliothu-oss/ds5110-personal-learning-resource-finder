"""Build the frozen CSV offline or independently retrieve versioned arXiv Atom records."""
import argparse
import csv
import json
import re
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = ROOT / "sources"
FIELDS = ("paper_id", "title", "abstract", "url", "published", "topic")

def fetch_atom(manifest):
    ns = "{http://www.w3.org/2005/Atom}"
    by_id = {}
    for start in range(0, len(manifest), 20):
        batch = manifest[start:start + 20]
        if start:
            time.sleep(3.2)
        requested = [p["paper_id"] + p["version"] for p in batch]
        query = urllib.parse.urlencode({"id_list": ",".join(requested), "max_results": len(batch)})
        request = urllib.request.Request("https://export.arxiv.org/api/query?" + query,
                                         headers={"User-Agent": "DS5110-Paper-Landscape/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            entries = ET.parse(response).getroot().findall(ns + "entry")
        for entry in entries:
            versioned = entry.findtext(ns + "id").rsplit("/", 1)[-1]
            if versioned not in requested:
                raise ValueError(f"Unexpected version from arXiv: {versioned}")
            by_id[versioned] = {k: entry.findtext(ns + tag) for k, tag in
                                (("title", "title"), ("abstract", "summary"), ("published", "published"))}
    for item in manifest:
        ident = item["paper_id"]
        yield dict(by_id[ident + item["version"]], **item, url="https://arxiv.org/abs/" + ident)

def render(records):
    result, ids, titles = [], set(), set()
    for rec in records:
        row = {k: " ".join(rec[k].split()) for k in FIELDS}
        row["published"] = row["published"][:10]
        key = re.sub(r"\W+", " ", row["title"].casefold()).strip()
        if row["paper_id"] in ids or key in titles:
            continue
        if not all(row.values()):
            raise ValueError("Missing metadata for " + row["paper_id"])
        ids.add(row["paper_id"])
        titles.add(key)
        result.append(row)
    return sorted(result, key=lambda row: row["paper_id"])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-output", type=Path, help="Re-fetch versioned metadata to a separate CSV for comparison")
    args = parser.parse_args()
    frozen = ROOT / "shared" / "papers.csv"
    target = args.api_output or frozen
    manifest = json.loads((SOURCES / "selection.json").read_text(encoding="utf-8"))["frozen"]
    if args.api_output and target.resolve() == frozen.resolve():
        parser.error("Use a separate path for the API comparison.")
    records = fetch_atom(manifest) if args.api_output else (json.loads(s) for s in
                (SOURCES / "records.jsonl").read_text(encoding="utf-8").splitlines())
    cleaned = render(records)
    if len(cleaned) != 100 or {r["paper_id"] for r in cleaned} != {r["paper_id"] for r in manifest}:
        raise ValueError("The frozen selection must contain 100 unique papers.")
    if sorted(sum(r["topic"] == t for r in cleaned) for t in {r["topic"] for r in cleaned}) != [20] * 5:
        raise ValueError("Expected 20 papers in each topic.")
    with target.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(cleaned)
    print(f"Wrote {len(cleaned)} records to {target}")

if __name__ == "__main__":
    main()
