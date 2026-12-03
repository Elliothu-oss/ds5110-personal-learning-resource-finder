"""Build the blinded sheets for the two human comparisons.

Reading order: ten held-out test questions, the same five papers the model ordered, shown with
their titles and abstracts in a seeded shuffle labeled A-E, without IDs, dates, scores or the
model's answer. Relevance: for every test question, the union of the top three from TF-IDF and
from embedding search, shuffled and labeled, without the method. keys.json maps the labels back
to paper IDs; raters should not open it before rating.

    python part_b/human/make_sheets.py
"""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import read_papers  # noqa: E402
from part_b.search import read_questions  # noqa: E402

SEED = 42
HELD_OUT = 10
LETTERS = "ABCDEFGHIJ"


def read_retrieved():
    hits = {}
    with (HERE.parent / "retrieved.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            hits.setdefault((row["q_id"], row["method"]), []).append(row["paper_id"])
    return hits


def shuffled(items, salt):
    rng = random.Random(int(hashlib.sha256(salt.encode("utf-8")).hexdigest()[:8], 16))
    items = list(items)
    rng.shuffle(items)
    return items


def paper_block(letter, paper):
    return f"**{letter}. {paper['title']}**\n\n{paper['abstract']}\n"


def main():
    papers = {p["paper_id"]: p for p in read_papers()}
    questions = [q for q in read_questions() if q["split"] == "test"]
    hits = read_retrieved()
    keys = {"ranking": {}, "relevance": {}}

    chosen = sorted(random.Random(SEED).sample([q["q_id"] for q in questions], HELD_OUT))
    lines = ["# Reading-order sheet (blinded)", "",
             "For each question below, decide the order in which you would tell a student to read the five papers. "
             "Write the letters in reading order, for example `C A E B D`, in the `order` column of your copy of "
             "`rankings_template.csv` (save it as `rankings_<yourname>.csv` and put your name in the `rater` column). "
             "Rank from the titles and abstracts only. Do not open `plans.json`, `keys.json`, the run files or the "
             "map viewer before you finish.", ""]
    for q in questions:
        if q["q_id"] not in chosen:
            continue
        order = shuffled(hits[(q["q_id"], "embedding")], "ranking:" + q["q_id"])
        keys["ranking"][q["q_id"]] = dict(zip(LETTERS, order))
        lines += [f"## {q['q_id']}: {q['question']}", ""]
        lines += [paper_block(letter, papers[pid]) for letter, pid in zip(LETTERS, order)]
    (HERE / "ranking_sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (HERE / "rankings_template.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rater", "q_id", "order"])
        writer.writerows(["", q_id, ""] for q_id in chosen)

    lines = ["# Relevance sheet (blinded)", "",
             "For each question, mark every listed paper with 1 if reading it would help answer the question and 0 "
             "if it would not. Judge each paper on its own from the title and abstract. The papers come from two "
             "search methods, mixed and shuffled, and the same paper can appear under different letters for different "
             "questions. Fill the `relevant` column of your copy of `relevance_template.csv` (save it as "
             "`relevance_<yourname>.csv` with your name in the `rater` column). Do not open `keys.json` or "
             "`retrieved.csv` before you finish.", ""]
    template_rows = []
    for q in questions:
        pool = list(dict.fromkeys(hits[(q["q_id"], "tfidf")][:3] + hits[(q["q_id"], "embedding")][:3]))
        order = shuffled(pool, "relevance:" + q["q_id"])
        keys["relevance"][q["q_id"]] = dict(zip(LETTERS, order))
        lines += [f"## {q['q_id']}: {q['question']}", ""]
        lines += [paper_block(letter, papers[pid]) for letter, pid in zip(LETTERS, order)]
        template_rows += [["", q["q_id"], letter, ""] for letter, _ in zip(LETTERS, order)]
    (HERE / "relevance_sheet.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with (HERE / "relevance_template.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["rater", "q_id", "label", "relevant"])
        writer.writerows(template_rows)
    (HERE / "keys.json").write_text(json.dumps(keys, indent=2) + "\n", encoding="utf-8")
    print(f"Ranking sheet: {len(chosen)} questions ({', '.join(chosen)}). "
          f"Relevance sheet: {len(questions)} questions, {len(template_rows)} judgments.")


if __name__ == "__main__":
    main()
