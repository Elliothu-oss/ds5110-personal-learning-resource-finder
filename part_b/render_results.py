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


def rater_suffix(block):
    n_q, n_r = block["n_questions"], block["n_raters"]
    return f" ({n_q} questions, {n_r} rater{'s' if n_r != 1 else ''})" if n_q else ""


def search_table(m):
    test, human = m["search"]["test"], m["search"]["human_precision_at_3"]
    ai = human.get("ai_raters", {"n_questions": 0, "n_raters": 0})
    rows = ["| Method | Topic precision at 3 | Topic precision at 5 | Human precision at 3 | AI-rater precision at 3 |",
            "| --- | ---: | ---: | ---: | ---: |"]
    for method, label in (("tfidf", "TF-IDF"), ("embedding", "Embedding (shared DistilBERT)")):
        rows.append(f"| {label} | {pct(test['topic_precision_at_3'][method], 1)} | {pct(test['topic_precision_at_5'][method], 1)} | "
                    f"{pct(human[method], 1)}{rater_suffix(human)} | {pct(ai.get(method), 1)}{rater_suffix(ai)} |")
    note = (f"\nTopic precision uses the {test['n_questions']} test questions and the frozen topic label of each paper. "
            f"The two methods share {num(test['top5_shared_mean'], 2)} of five papers on average and return the same first paper for "
            f"{pct(test['same_top_paper_rate'])} of the questions. Human precision uses people’s blinded judgments "
            f"(human-rated questions: {human['n_questions']}). AI-rater precision uses the blinded judgments of AI reference raters "
            f"and is not a human measure.")
    if ai.get("inter_rater_label_agreement") is not None:
        note += f" The AI raters give the same label to {pct(ai['inter_rater_label_agreement'])} of the {ai['inter_rater_labels']} papers they both judged."
    rows.append(note)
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


def order_rows(p, who):
    return [f"| Order | Agreement with the {who} |", "| --- | ---: |",
            f"| LLM plan (first run) | {pct(p['llm_run1'], 1)} |",
            f"| LLM plan (mean of three runs) | {pct(p['llm_mean_over_runs'], 1)} |",
            f"| Oldest-first | {pct(p['oldest_first'], 1)} |",
            f"| Similarity-first | {pct(p['similarity_first'], 1)} |",
            f"| Random order (1,000 draws) | {pct(p['random'], 1)} |"]


def human_order_table(m):
    h = m["plans"]["human_order_agreement"]
    ai = h.get("ai_raters", {"n_questions": 0})
    parts = []
    if h["n_questions"]:
        raters = "; ".join(f"{name}: {v['n_questions']} questions" for name, v in h["per_rater"].items() if v.get("kind", "human") == "human")
        parts.append("\n".join(order_rows(h["pooled"], "human order")))
        line = (f"Human-rated questions: {h['n_questions']} ({h['n_judgments']} rankings from {h['n_raters']} rater"
                f"{'s' if h['n_raters'] != 1 else ''}; {raters}).")
        if h["inter_rater_agreement"] is not None:
            line += f" The human raters agree with each other on {pct(h['inter_rater_agreement'], 1)} of the pairs."
        parts.append(line)
    else:
        parts.append("Human-rated questions so far: 0. Fill `part_b/human/rankings_<name>.csv` from `part_b/human/ranking_sheet.md`, "
                     "then rerun `python part_b/evaluate.py`.")
    if ai["n_questions"]:
        raters = "; ".join(f"{name}: {v['n_questions']} questions" for name, v in h["per_rater"].items() if v.get("kind") == "ai")
        parts.append("\n".join(order_rows(ai["pooled"], "AI reference order")))
        line = (f"AI reference raters, not humans: {ai['n_raters']} fresh Claude sessions that saw only the blinded sheet "
                f"({ai['n_judgments']} rankings over {ai['n_questions']} questions; {raters}).")
        if ai["inter_rater_agreement"] is not None:
            line += f" They agree with each other on {pct(ai['inter_rater_agreement'], 1)} of the pairs."
        if h.get("human_vs_ai_agreement") is not None:
            line += f" Human and AI orders agree on {pct(h['human_vs_ai_agreement'], 1)} of the pairs."
        parts.append(line)
    return "\n\n".join(parts)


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
