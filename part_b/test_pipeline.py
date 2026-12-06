"""Exercise evaluate.py and check_handoff.py on synthetic runs in a temporary folder, without the model.

    python part_b/test_pipeline.py
"""
import csv
import json
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import part_b.plan as plan  # noqa: E402
from part_b.search import read_questions  # noqa: E402

PY = sys.executable


def synthetic_record(question, retrieved, order, roles, papers, run_seed, attempts=1, fallback=False):
    ids = [h["paper_id"] for h in retrieved]
    steps = [{"step": n, "paper_id": pid, "role": role, "reason": f"Synthetic reason for step {n}.",
              "quote": plan.first_sentence(papers[pid]["abstract"])} for n, (pid, role) in enumerate(zip(order, roles), 1)]
    good = {"attempt": 1, "request": {}, "response": {}, "text": json.dumps({"steps": steps}), "errors": []}
    bad_steps = json.loads(good["text"])["steps"]
    bad_steps[0]["quote"] = "not in the abstract"
    bad = {"attempt": 1, "request": {}, "response": {}, "text": json.dumps({"steps": bad_steps}),
           "errors": [f"Paper {bad_steps[0]['paper_id']}: the quote is not an exact substring of its abstract."]}
    detail = [good] if attempts == 1 else [bad, dict(good, attempt=2)]
    if fallback:
        detail = [bad, dict(bad, attempt=2)]
        steps = plan.oldest_first(ids, papers, "synthetic failure.")
    return {"question": question, "retrieval": "embedding", "retrieved": retrieved,
            "presented_order": plan.presentation_order(question, ids), "steps": steps, "fallback": fallback,
            "attempts": len(detail), "model": "synthetic", "effort": "n/a", "prompt_version": 0,
            "prompt_sha256": "0" * 64, "timestamp": "1970-01-01T00:00:00+00:00", "from_cache": False,
            "attempts_detail": detail}


def main():
    papers = plan.papers_by_id()
    questions = read_questions()
    retrieved = {}
    with (HERE / "retrieved.csv").open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] == "embedding":
                retrieved.setdefault(row["q_id"], []).append({"paper_id": row["paper_id"], "score": float(row["score"])})
    tmp = Path(tempfile.mkdtemp(prefix="direction_pipeline_"))
    try:
        plans, cache = {}, {}
        for q in questions:
            runs = 1 if q["split"] == "dev" else 3
            rng = random.Random(q["q_id"])
            base = [h["paper_id"] for h in retrieved[q["q_id"]]]
            rng.shuffle(base)
            for r in range(1, runs + 1):
                order = list(base) if r < 3 else rng.sample(base, 5)
                roles = [rng.choice(plan.ROLES) for _ in order]
                rec = synthetic_record(q["question"], retrieved[q["q_id"]], order, roles, papers, r,
                                       attempts=2 if (q["q_id"], r) == ("q10", 2) else 1,
                                       fallback=(q["q_id"], r) == ("q11", 3))
                path = tmp / "runs" / q["split"] / f"{q['q_id']}_r{r}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(rec), encoding="utf-8")
                if r == 1:
                    plans[q["q_id"]] = rec["steps"]
                    cache[plan.cache_key(q["question"])] = {k: v for k, v in rec.items() if k != "attempts_detail"}
        (tmp / "plans.json").write_text(json.dumps(plans), encoding="utf-8")
        (tmp / "cache.json").write_text(json.dumps(cache), encoding="utf-8")
        human = tmp / "human"
        human.mkdir()
        keys = json.loads((HERE / "human" / "keys.json").read_text(encoding="utf-8"))
        shutil.copy(HERE / "human" / "keys.json", human / "keys.json")
        with (human / "rankings_tester.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["rater", "q_id", "order"])
            for q_id, letters in keys["ranking"].items():
                w.writerow(["tester", q_id, " ".join(random.Random(q_id).sample(sorted(letters), len(letters)))])
        with (human / "relevance_tester.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["rater", "q_id", "label", "relevant"])
            for q_id, letters in keys["relevance"].items():
                for letter in letters:
                    w.writerow(["tester", q_id, letter, random.Random(q_id + letter).choice("01")])

        out = subprocess.run([PY, str(HERE / "evaluate.py"), "--runs-dir", str(tmp / "runs"), "--out",
                              str(tmp / "metrics.json"), "--human-dir", str(human)], capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        m = json.loads((tmp / "metrics.json").read_text(encoding="utf-8"))
        p = m["plans"]
        assert p["runs_per_split"] == {"dev": 5, "test": 60}
        assert p["faithfulness_all_runs"]["n_runs"] == 65 and p["faithfulness_all_runs"]["fallbacks"] == 1
        assert p["faithfulness_all_runs"]["retries"] == 2 and p["faithfulness_test_runs"]["first_attempt_valid_rate"] == 58 / 60
        assert p["repeatability_test"]["n_questions"] == 20 and 0 < p["repeatability_test"]["pairwise_order_agreement"] < 1
        assert p["baseline_coincidence_test"]["n_runs"] == 60
        h = p["human_order_agreement"]
        assert h["n_raters"] == 1 and h["n_questions"] == 10 and h["per_rater"]["tester"]["n_questions"] == 10
        assert all(0 <= h["pooled"][k] <= 1 for k in ("llm_run1", "oldest_first", "similarity_first", "random"))
        s = m["search"]["human_precision_at_3"]
        assert s["n_raters"] == 1 and s["n_questions"] == 20 and all(0 <= s[k] <= 1 for k in ("tfidf", "embedding"))
        assert len(m["per_question"]) == 25
        print("evaluate.py: metrics computed for 65 synthetic runs, 10 synthetic rankings and 107 synthetic judgments")

        out = subprocess.run([PY, str(HERE / "check_handoff.py"), "--plans", str(tmp / "plans.json"), "--cache",
                              str(tmp / "cache.json")], capture_output=True, text=True)
        print(out.stdout.strip())
        assert out.returncode == 0, out.stderr
        print("All pipeline checks passed.")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
