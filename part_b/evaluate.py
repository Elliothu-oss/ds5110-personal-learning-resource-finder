"""Measure the Direction part: search precision, plan faithfulness, repeatability, and order agreement.

Reads retrieved.csv, the frozen-prompt runs under runs/dev and runs/test, and any completed human
sheets under human/ (rankings_<name>.csv, relevance_<name>.csv). A name that starts with ai- marks an AI
reference rater, reported apart from the human raters. Writes metrics.json.

    python part_b/evaluate.py
"""
import argparse
import csv
import datetime as dt
import glob
import itertools
import json
import random
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import read_papers  # noqa: E402
from part_b.search import METHODS, read_questions  # noqa: E402

SEED = 42
RANDOM_ORDERS = 1000
QUOTE_WORDS = (8, 25)


def mean(values):
    values = list(values)
    return float(statistics.fmean(values)) if values else None


def pair_agreement(first, second):
    """Share of the ten paper pairs placed in the same relative order by both sequences."""
    pos_a = {x: i for i, x in enumerate(first)}
    pos_b = {x: i for i, x in enumerate(second)}
    pairs = list(itertools.combinations(first, 2))
    return sum((pos_a[x] < pos_a[y]) == (pos_b[x] < pos_b[y]) for x, y in pairs) / len(pairs)


def read_csv(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_retrieved():
    hits = {}
    for row in read_csv(HERE / "retrieved.csv"):
        hits.setdefault((row["q_id"], row["method"]), []).append(row["paper_id"])
    return hits


def read_runs(runs_dir):
    """{q_id: {run_index: record}} for the frozen-prompt runs of both splits."""
    runs = {}
    for path in sorted(glob.glob(str(runs_dir / "*" / "q*_r*.json"))):
        split = Path(path).parent.name
        if split not in ("dev", "test"):
            continue
        q_id, run = re.match(r"(q\d+)_r(\d+)", Path(path).stem).groups()
        runs.setdefault(q_id, {})[int(run)] = json.loads(Path(path).read_text(encoding="utf-8"))
    return runs


def order_of(record):
    return [s["paper_id"] for s in sorted(record["steps"], key=lambda s: s["step"])]


def oldest_first(ids, papers):
    return sorted(ids, key=lambda i: (papers[i]["published"], i))


def attempt_steps(attempt):
    try:
        steps = json.loads(attempt["text"])["steps"]
        return steps if isinstance(steps, list) else None
    except (ValueError, KeyError, TypeError):
        return None


def faithfulness(records, papers):
    first_valid = fallbacks = quote_total = quote_exact = id_sets_right = 0
    error_kinds = Counter()
    quote_words, one_sentence, roles, first_roles = [], [], Counter(), Counter()
    for rec in records:
        attempts = rec.get("attempts_detail", [])
        first = attempts[0] if attempts else {"errors": ["missing"], "text": ""}
        first_valid += not first["errors"]
        fallbacks += rec["fallback"]
        for err in first["errors"]:
            kind = ("quote" if "quote" in err else "paper_id" if "paper ID" in err else "step" if "Step" in err
                    else "role" if "role" in err else "reason" if "reason" in err else "format")
            error_kinds[kind] += 1
        steps = attempt_steps(first)
        if steps:
            ids = sorted(str(s.get("paper_id", "")) for s in steps)
            id_sets_right += ids == sorted(h["paper_id"] for h in rec["retrieved"])
            for s in steps:
                quote, pid = s.get("quote"), str(s.get("paper_id", ""))
                if isinstance(quote, str) and quote.strip():
                    quote_total += 1
                    quote_exact += pid in papers and quote.strip() in papers[pid]["abstract"]
        if not rec["fallback"]:
            for s in rec["steps"]:
                words = len(s["quote"].split())
                quote_words.append(words)
                one_sentence.append(len(re.findall(r"[.!?](?:\s|$)", s["reason"].strip())) <= 1)
                roles[s["role"]] += 1
            first_roles[rec["steps"][0]["role"]] += 1
    n = len(records)
    return {
        "n_runs": n,
        "first_attempt_valid_rate": first_valid / n if n else None,
        "final_valid_rate": (n - fallbacks) / n if n else None,
        "fallbacks": fallbacks,
        "retries": sum(rec["attempts"] > 1 for rec in records),
        "first_attempt_error_kinds": dict(error_kinds),
        "first_attempt_id_set_correct_rate": id_sets_right / n if n else None,
        "first_attempt_quote_exact_rate": quote_exact / quote_total if quote_total else None,
        "first_attempt_quotes_checked": quote_total,
        "quote_words_mean": mean(quote_words),
        "quote_words_range": [min(quote_words), max(quote_words)] if quote_words else None,
        "quote_within_8_to_25_words_rate": mean(QUOTE_WORDS[0] <= w <= QUOTE_WORDS[1] for w in quote_words),
        "reason_one_sentence_rate": mean(one_sentence),
        "role_counts": dict(roles),
        "first_step_role_counts": dict(first_roles),
    }


def repeatability(test_runs):
    pair_scores, identical, first_same, role_same = [], [], [], []
    for q_id, by_run in test_runs.items():
        if len(by_run) < 2:
            continue
        recs = [by_run[r] for r in sorted(by_run)]
        orders = [order_of(r) for r in recs]
        pair_scores += [pair_agreement(a, b) for a, b in itertools.combinations(orders, 2)]
        identical.append(all(o == orders[0] for o in orders))
        first_same.append(all(o[0] == orders[0][0] for o in orders))
        roles = [{s["paper_id"]: s["role"] for s in r["steps"]} for r in recs]
        role_same += [all(r[pid] == roles[0][pid] for r in roles) for pid in orders[0]]
    return {"n_questions": len(identical), "runs_per_question": 3 if identical else 0,
            "pairwise_order_agreement": mean(pair_scores), "identical_order_rate": mean(identical),
            "same_first_paper_rate": mean(first_same), "same_role_rate": mean(role_same)}


def baseline_coincidence(runs, papers):
    with_oldest, with_similarity, same_oldest, same_similarity, oldest_vs_similarity = [], [], [], [], []
    for q_id, by_run in runs.items():
        for rec in by_run.values():
            llm = order_of(rec)
            ids = [h["paper_id"] for h in rec["retrieved"]]
            oldest, similar = oldest_first(ids, papers), ids
            with_oldest.append(pair_agreement(llm, oldest))
            with_similarity.append(pair_agreement(llm, similar))
            same_oldest.append(llm == oldest)
            same_similarity.append(llm == similar)
        rec = by_run[min(by_run)]
        ids = [h["paper_id"] for h in rec["retrieved"]]
        oldest_vs_similarity.append(pair_agreement(oldest_first(ids, papers), ids))
    return {"n_runs": len(with_oldest), "agreement_with_oldest_first": mean(with_oldest),
            "agreement_with_similarity_first": mean(with_similarity),
            "identical_to_oldest_first_rate": mean(same_oldest),
            "identical_to_similarity_first_rate": mean(same_similarity),
            "oldest_first_vs_similarity_first": mean(oldest_vs_similarity)}


HUMAN_DIR = HERE / "human"


def human_files(kind):
    files = {}
    for path in sorted(glob.glob(str(HUMAN_DIR / f"{kind}_*.csv"))):
        if Path(path).stem.endswith("_template"):
            continue
        rows = [r for r in read_csv(path) if (r.get("order") or r.get("relevant") or "").strip()]
        if rows:
            files[Path(path).stem.split("_", 1)[1]] = rows
    return files


def human_orders(keys):
    """{rater: {q_id: [paper_id in the rater's reading order]}}"""
    result = {}
    for rater, rows in human_files("rankings").items():
        for row in rows:
            q_id, letters = row["q_id"], re.findall(r"[A-Za-z]", row["order"])
            key = keys["ranking"].get(q_id, {})
            letters = [x.upper() for x in letters]
            if sorted(letters) != sorted(key):
                raise SystemExit(f"{rater} {q_id}: order {row['order']!r} must use each of {''.join(key)} once.")
            result.setdefault(rater, {})[q_id] = [key[x] for x in letters]
    return result


AI_PREFIX = "ai-"
ORDER_KEYS = ("llm_run1", "llm_mean_over_runs", "oldest_first", "similarity_first", "random")


def rater_kind(name):
    """Sheets filled by a person are human; files named rankings_ai-<model>.csv hold AI reference ratings."""
    return "ai" if name.startswith(AI_PREFIX) else "human"


def human_order_agreement(runs, papers, keys):
    """Pairwise agreement of each candidate order with the rater orders, by rater kind.

    The top-level fields are the human measure the README asks for. AI reference raters are
    reported under "ai_raters" and are never counted as human.
    """
    orders = human_orders(keys)
    rng = random.Random(SEED)
    per_rater = {}
    pooled = {"human": {k: [] for k in ORDER_KEYS}, "ai": {k: [] for k in ORDER_KEYS}}
    for rater, by_q in orders.items():
        kind = rater_kind(rater)
        scores = {k: [] for k in ORDER_KEYS}
        for q_id, reference in by_q.items():
            if q_id not in runs:
                continue
            recs = runs[q_id]
            ids = [h["paper_id"] for h in recs[min(recs)]["retrieved"]]
            scores["llm_run1"].append(pair_agreement(order_of(recs[min(recs)]), reference))
            scores["llm_mean_over_runs"].append(mean(pair_agreement(order_of(r), reference) for r in recs.values()))
            scores["oldest_first"].append(pair_agreement(oldest_first(ids, papers), reference))
            scores["similarity_first"].append(pair_agreement(ids, reference))
            scores["random"].append(mean(pair_agreement(rng.sample(ids, len(ids)), reference) for _ in range(RANDOM_ORDERS)))
        per_rater[rater] = {"kind": kind, "n_questions": len(scores["llm_run1"]), **{k: mean(v) for k, v in scores.items()}}
        for k, v in scores.items():
            pooled[kind][k] += v

    def block(kind):
        names = [r for r in orders if rater_kind(r) == kind]
        inter = [pair_agreement(orders[a][q], orders[b][q])
                 for a, b in itertools.combinations(names, 2) for q in orders[a] if q in orders[b]]
        return {"n_raters": len(names), "n_questions": len({q for r in names for q in orders[r]}),
                "n_judgments": sum(len(orders[r]) for r in names),
                "pooled": {k: mean(v) for k, v in pooled[kind].items()},
                "inter_rater_agreement": mean(inter), "inter_rater_pairs": len(inter)}

    cross = [pair_agreement(orders[a][q], orders[b][q]) for a in orders for b in orders
             if rater_kind(a) == "human" and rater_kind(b) == "ai" for q in orders[a] if q in orders[b]]
    return {**block("human"), "per_rater": per_rater, "ai_raters": block("ai"),
            "human_vs_ai_agreement": mean(cross), "human_vs_ai_pairs": len(cross)}


def human_precision(hits, keys):
    """Precision at three of each search method under the rater labels, by rater kind (top level: human)."""
    per_rater, labels_by = {}, {}
    pooled = {"human": {m: [] for m in METHODS}, "ai": {m: [] for m in METHODS}}
    questions_by = {"human": set(), "ai": set()}
    for rater, rows in human_files("relevance").items():
        kind = rater_kind(rater)
        judged = {}
        for row in rows:
            pid = keys["relevance"].get(row["q_id"], {}).get(row["label"].strip().upper())
            if pid is None or row["relevant"].strip() not in ("0", "1"):
                raise SystemExit(f"{rater} {row['q_id']} {row['label']}: relevant must be 0 or 1 for a listed label.")
            judged.setdefault(row["q_id"], {})[pid] = int(row["relevant"])
        labels_by[rater] = judged
        scores = {m: [] for m in METHODS}
        for q_id, labels in judged.items():
            top3 = {m: hits[(q_id, m)][:3] for m in METHODS}
            if any(pid not in labels for m in METHODS for pid in top3[m]):
                continue  # the question is only partly judged
            questions_by[kind].add(q_id)
            for m in METHODS:
                scores[m].append(mean(labels[pid] for pid in top3[m]))
        per_rater[rater] = {"kind": kind, "n_questions": len(scores[METHODS[0]]), **{m: mean(v) for m, v in scores.items()}}
        for m in METHODS:
            pooled[kind][m] += scores[m]

    def label_agreement(names):
        same = []
        for a, b in itertools.combinations(names, 2):
            for q_id, labels in labels_by[a].items():
                other = labels_by[b].get(q_id, {})
                same += [labels[p] == other[p] for p in labels if p in other]
        return mean(same), len(same)

    def block(kind):
        names = [r for r in per_rater if per_rater[r]["kind"] == kind]
        agree, n = label_agreement(names)
        return {"n_raters": len(names), "n_questions": len(questions_by[kind]),
                "n_question_ratings": len(pooled[kind][METHODS[0]]),
                **{m: mean(v) for m, v in pooled[kind].items()},
                "inter_rater_label_agreement": agree, "inter_rater_labels": n}

    return {**block("human"), "per_rater": per_rater, "ai_raters": block("ai")}


def search_metrics(questions, hits, topics, papers):
    out = {}
    for split in ("test", "dev"):
        qs = [q for q in questions if q["split"] == split]
        res = {"n_questions": len(qs)}
        for k in (3, 5):
            res[f"topic_precision_at_{k}"] = {
                m: mean(mean(papers[p]["topic"] == topics[q["q_id"]] for p in hits[(q["q_id"], m)][:k]) for q in qs)
                for m in METHODS}
        res["top5_shared_mean"] = mean(len(set(hits[(q["q_id"], "tfidf")]) & set(hits[(q["q_id"], "embedding")])) for q in qs)
        res["same_top_paper_rate"] = mean(hits[(q["q_id"], "tfidf")][0] == hits[(q["q_id"], "embedding")][0] for q in qs)
        out[split] = res
    return out


def per_question(questions, runs, papers, topics):
    rows = []
    for q in questions:
        by_run = runs.get(q["q_id"], {})
        if not by_run:
            continue
        rec = by_run[min(by_run)]
        ids = [h["paper_id"] for h in rec["retrieved"]]
        rows.append({"q_id": q["q_id"], "split": q["split"], "topic": topics[q["q_id"]],
                     "retrieved_topics": [papers[i]["topic"] == topics[q["q_id"]] for i in ids],
                     "orders": {f"r{r}": order_of(by_run[r]) for r in sorted(by_run)},
                     "roles_r1": [s["role"] for s in rec["steps"]],
                     "fallback": {f"r{r}": by_run[r]["fallback"] for r in sorted(by_run)},
                     "attempts": {f"r{r}": by_run[r]["attempts"] for r in sorted(by_run)},
                     "agreement_with_oldest_first_r1": pair_agreement(order_of(rec), oldest_first(ids, papers)),
                     "agreement_with_similarity_first_r1": pair_agreement(order_of(rec), ids)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", default=str(HERE / "runs"))
    parser.add_argument("--out", default=str(HERE / "metrics.json"))
    parser.add_argument("--human-dir", default=str(HERE / "human"))
    args = parser.parse_args()
    global HUMAN_DIR
    HUMAN_DIR = Path(args.human_dir)
    papers = {p["paper_id"]: p for p in read_papers()}
    questions = read_questions()
    topics = {r["q_id"]: r["topic"] for r in read_csv(HERE / "question_topics.csv")}
    hits = read_retrieved()
    runs = read_runs(Path(args.runs_dir))
    keys_path = HUMAN_DIR / "keys.json"
    keys = json.loads(keys_path.read_text(encoding="utf-8")) if keys_path.is_file() else {"ranking": {}, "relevance": {}}
    split_of = {q["q_id"]: q["split"] for q in questions}
    test_runs = {q: r for q, r in runs.items() if split_of.get(q) == "test"}
    all_records = [rec for by_run in runs.values() for rec in by_run.values()]
    prompt = json.loads((HERE / "prompt.json").read_text(encoding="utf-8"))
    metrics = {
        "generated": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "model": prompt["model"], "effort": prompt["effort"], "prompt_version": prompt["version"],
        "prompt_frozen_on": prompt.get("frozen_on"),
        "questions": dict(Counter(q["split"] for q in questions)),
        "search": {**search_metrics(questions, hits, topics, papers),
                   "human_precision_at_3": human_precision(hits, keys)},
        "plans": {
            "runs_per_split": {s: sum(len(r) for q, r in runs.items() if split_of.get(q) == s) for s in ("dev", "test")},
            "faithfulness_all_runs": faithfulness(all_records, papers),
            "faithfulness_test_runs": faithfulness([r for by in test_runs.values() for r in by.values()], papers),
            "repeatability_test": repeatability(test_runs),
            "baseline_coincidence_test": baseline_coincidence(test_runs, papers),
            "human_order_agreement": human_order_agreement(runs, papers, keys),
        },
        "per_question": per_question(questions, runs, papers, topics),
    }
    Path(args.out).write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {k: v for k, v in metrics["plans"].items() if k != "human_order_agreement"}
    summary["human_order_agreement"] = {k: metrics["plans"]["human_order_agreement"][k] for k in ("n_raters", "n_questions", "pooled", "ai_raters")}
    summary["search"] = metrics["search"]
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
