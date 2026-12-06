"""Insert tables built from metrics.json and cache.json into report.md and slides.md.

Each target file holds blocks such as <!-- table:search --> ... <!-- /table:search -->. The text
between the markers is replaced; everything else stays. Values that need model runs or human
ratings read "pending" until those exist.

    python part_b/render_results.py
"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEMO = "I want to learn how to build an AI agent"


def pct(value, digits=0):
    return "pending" if value is None else f"{100 * value:.{digits}f}%"


def num(value, digits=2):
    return "pending" if value is None else f"{value:.{digits}f}"


def search_table(m):
    test, human = m["search"]["test"], m["search"]["human_precision_at_3"]
    n_h = human["n_questions"]
    rows = ["| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 |", "| --- | ---: | ---: | ---: |"]
    raters = f"{human['n_raters']} rater{'s' if human['n_raters'] != 1 else ''}"
    suffix = f" ({n_h} questions, {raters})" if n_h else ""
    for method, label in (("tfidf", "TF-IDF"), ("embedding", "Embedding (shared DistilBERT)")):
        rows.append(f"| {label} | {pct(test['topic_precision_at_3'][method], 1)} | {pct(test['topic_precision_at_5'][method], 1)} | "
                    f"{pct(human[method], 1)}{suffix} |")
    rows.append(f"\nTopic precision uses the {test['n_questions']} test questions and the frozen topic label of each paper. "
                f"The two methods share {num(test['top5_shared_mean'], 2)} of five papers on average and return the same first paper for "
                f"{pct(test['same_top_paper_rate'])} of the questions.")
    return "\n".join(rows)


def faithfulness_table(m):
    f = m["plans"]["faithfulness_all_runs"]
    t = m["plans"]["faithfulness_test_runs"]
    if not f["n_runs"]:
        return "Pending: no model runs yet. Run `python part_b/run_all.py`."
    rows = ["| Check | All runs | Test runs |", "| --- | ---: | ---: |",
            f"| Runs recorded | {f['n_runs']} | {t['n_runs']} |",
            f"| Valid at the first attempt | {pct(f['first_attempt_valid_rate'], 1)} | {pct(t['first_attempt_valid_rate'], 1)} |",
            f"| Valid after one retry | {pct(f['final_valid_rate'], 1)} | {pct(t['final_valid_rate'], 1)} |",
            f"| Oldest-first fallbacks | {f['fallbacks']} | {t['fallbacks']} |",
            f"| Paper ID sets correct at the first attempt | {pct(f['first_attempt_id_set_correct_rate'], 1)} | {pct(t['first_attempt_id_set_correct_rate'], 1)} |",
            f"| Quotes found verbatim at the first attempt | {pct(f['first_attempt_quote_exact_rate'], 1)} ({f['first_attempt_quotes_checked']} quotes) | {pct(t['first_attempt_quote_exact_rate'], 1)} ({t['first_attempt_quotes_checked']} quotes) |",
            f"| Quote length within 8 to 25 words | {pct(f['quote_within_8_to_25_words_rate'], 1)} | {pct(t['quote_within_8_to_25_words_rate'], 1)} |",
            f"| Reason is one sentence | {pct(f['reason_one_sentence_rate'], 1)} | {pct(t['reason_one_sentence_rate'], 1)} |"]
    roles = ", ".join(f"{k} {v}" for k, v in sorted(f["role_counts"].items()))
    first = ", ".join(f"{k} {v}" for k, v in sorted(f["first_step_role_counts"].items()))
    rows.append(f"\nRoles over all steps: {roles}. Role of the first step: {first}.")
    return "\n".join(rows)


def repeatability_table(m):
    r, b = m["plans"]["repeatability_test"], m["plans"]["baseline_coincidence_test"]
    if not r["n_questions"]:
        return "Pending: no test runs yet."
    return "\n".join([
        "| Comparison | Pairwise order agreement | Identical orders |", "| --- | ---: | ---: |",
        f"| LLM run vs LLM run ({r['n_questions']} questions, 3 runs each) | {pct(r['pairwise_order_agreement'], 1)} | {pct(r['identical_order_rate'], 1)} |",
        f"| LLM plan vs oldest-first | {pct(b['agreement_with_oldest_first'], 1)} | {pct(b['identical_to_oldest_first_rate'], 1)} |",
        f"| LLM plan vs similarity-first | {pct(b['agreement_with_similarity_first'], 1)} | {pct(b['identical_to_similarity_first_rate'], 1)} |",
        f"| Oldest-first vs similarity-first | {pct(b['oldest_first_vs_similarity_first'], 1)} | |",
        f"\nAcross the three runs the first paper stays the same for {pct(r['same_first_paper_rate'])} of the questions and a "
        f"paper keeps its role for {pct(r['same_role_rate'])} of the paper-question pairs."])


def human_order_table(m):
    h = m["plans"]["human_order_agreement"]
    if not h["n_questions"]:
        return ("Pending: no human reading orders yet. Fill `part_b/human/rankings_<name>.csv` from "
                "`part_b/human/ranking_sheet.md`, then rerun `python part_b/evaluate.py`. Human-rated questions so far: 0.")
    p = h["pooled"]
    rows = ["| Order | Agreement with the human order |", "| --- | ---: |",
            f"| LLM plan (first run) | {pct(p['llm_run1'], 1)} |",
            f"| LLM plan (mean of three runs) | {pct(p['llm_mean_over_runs'], 1)} |",
            f"| Oldest-first | {pct(p['oldest_first'], 1)} |",
            f"| Similarity-first | {pct(p['similarity_first'], 1)} |",
            f"| Random order (1,000 draws) | {pct(p['random'], 1)} |"]
    raters = "; ".join(f"{name}: {v['n_questions']} questions" for name, v in h["per_rater"].items())
    rows.append((f"\nHuman-rated questions: {h['n_questions']} ({h['n_judgments']} rankings from {h['n_raters']} rater"
                f"{'s' if h['n_raters'] != 1 else ''}; {raters}). "
                + (f"The raters agree with each other on {pct(h['inter_rater_agreement'], 1)} of the pairs." if h["inter_rater_agreement"] is not None else "")).rstrip())
    return "\n".join(rows)


def demo_plan_block():
    cache_path = HERE / "cache.json"
    if not cache_path.is_file():
        return "Pending: the demo question has not been run yet."
    plan = json.loads(cache_path.read_text(encoding="utf-8")).get(" ".join(DEMO.split()).casefold())
    if not plan:
        return "Pending: the demo question has not been run yet."
    import sys
    sys.path.insert(0, str(HERE.parent))
    from shared.encoder import read_papers
    papers = {p["paper_id"]: p for p in read_papers()}
    lines = []
    for s in sorted(plan["steps"], key=lambda s: s["step"]):
        p = papers[s["paper_id"]]
        lines.append(f"{s['step']}. **{p['title']}** ({p['published'][:4]}, {s['role']}). {s['reason']}  \n   \u201c{s['quote']}\u201d")
    note = " (oldest-first fallback)" if plan["fallback"] else ""
    return f"Model {plan['model']}, prompt version {plan['prompt_version']}, run {plan['timestamp'][:10]}{note}.\n\n" + "\n".join(lines)


def render(path, blocks):
    text = path.read_text(encoding="utf-8")
    for name, body in blocks.items():
        pattern = re.compile(rf"(<!-- table:{name} -->\n)[\s\S]*?(\n<!-- /table:{name} -->)")
        if pattern.search(text):
            text = pattern.sub(lambda mt: mt.group(1) + body + mt.group(2), text)
    path.write_text(text, encoding="utf-8")


def main():
    m = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    blocks = {"search": search_table(m), "faithfulness": faithfulness_table(m), "repeatability": repeatability_table(m),
              "human_order": human_order_table(m), "demo_plan": demo_plan_block()}
    for name in ("report.md", "slides.md"):
        if (HERE / name).is_file():
            render(HERE / name, blocks)
            print(f"Updated {name}.")


if __name__ == "__main__":
    main()
