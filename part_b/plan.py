"""Direction: build a five-step reading plan for a learning question with a frozen prompt.

get_plan(question) retrieves five papers with the shared encoder, asks the language model to order
them, validates the answer against the frozen corpus, retries once, and otherwise returns an
explicitly labeled oldest-first fallback. Every live call is recorded under part_b/runs. Questions
already answered are served from part_b/cache.json, so the demo works offline.
"""
import argparse
import datetime as dt
import hashlib
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import read_papers  # noqa: E402
from part_b.search import normalize, retrieve  # noqa: E402

PROMPT_FILE = HERE / "prompt.json"
PROMPT = json.loads(PROMPT_FILE.read_text(encoding="utf-8"))
PROMPT_SHA256 = hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest()
RUNS = HERE / "runs"
CACHE = HERE / "cache.json"
ROLES = ("theory", "method", "application")
FALLBACK_ROLE = "fallback"
STEP_KEYS = ("step", "paper_id", "role", "reason", "quote")


def papers_by_id():
    return {p["paper_id"]: p for p in read_papers()}


def cache_key(question):
    return normalize(question).casefold()


def load_cache():
    if CACHE.is_file():
        return json.loads(CACHE.read_text(encoding="utf-8"))
    return {}


def presentation_order(question, paper_ids):
    """Shuffle the retrieved papers with a seed taken from the question text. The model then sees
    neither the search ranking nor the chronology, and repeated runs see the same order."""
    seed = int(hashlib.sha256(normalize(question).encode("utf-8")).hexdigest()[:8], 16)
    order = list(paper_ids)
    random.Random(seed).shuffle(order)
    return order


def render_user(question, ordered_ids, papers):
    blocks = [PROMPT["paper_template"].format(paper_id=i, title=papers[i]["title"],
                                              year=papers[i]["published"][:4],
                                              abstract=papers[i]["abstract"]) for i in ordered_ids]
    return PROMPT["user_template"].format(question=normalize(question), papers="\n\n".join(blocks))


def validate(steps, retrieved_ids, papers):
    """Return the rule violations of a candidate plan. An empty list means the plan is valid."""
    if not isinstance(steps, list) or len(steps) != 5:
        return ["Expected a list of exactly 5 steps."]
    if any(not isinstance(s, dict) for s in steps):
        return ["Every step must be an object with step, paper_id, role, reason and quote."]
    errors = []
    numbers = [s.get("step") for s in steps]
    if sorted(n for n in numbers if type(n) is int) != [1, 2, 3, 4, 5]:
        errors.append(f"Step numbers must be exactly 1, 2, 3, 4 and 5 (got {numbers}).")
    ids = [str(s.get("paper_id", "")) for s in steps]
    if sorted(ids) != sorted(retrieved_ids):
        errors.append(f"Use each retrieved paper ID exactly once: expected {sorted(retrieved_ids)}, got {ids}.")
    for s in steps:
        pid = str(s.get("paper_id", ""))
        if s.get("role") not in ROLES:
            errors.append(f"Paper {pid}: role must be one of {', '.join(ROLES)} (got {s.get('role')!r}).")
        reason = s.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            errors.append(f"Paper {pid}: reason must be a nonempty sentence.")
        quote = s.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            errors.append(f"Paper {pid}: quote must be a nonempty passage from the abstract.")
        elif pid in papers and quote.strip() not in papers[pid]["abstract"]:
            errors.append(f"Paper {pid}: the quote is not an exact substring of its abstract: {quote.strip()!r}.")
    return errors


def clean_steps(steps):
    """Keep the five fields, strip surrounding whitespace and sort by step number."""
    cleaned = [{"step": int(s["step"]), "paper_id": str(s["paper_id"]), "role": s["role"],
                "reason": s["reason"].strip(), "quote": s["quote"].strip()} for s in steps]
    return sorted(cleaned, key=lambda s: s["step"])


def first_sentence(text):
    match = re.match(r".+?[.!?](?=\s|$)", text)
    return match.group(0) if match else text[:120]


def oldest_first(retrieved_ids, papers, note):
    """Explicitly labeled fallback: publication order, with the first sentence of each abstract as the quote."""
    ordered = sorted(retrieved_ids, key=lambda i: (papers[i]["published"], i))
    return [{"step": n, "paper_id": pid, "role": FALLBACK_ROLE,
             "reason": f"Fallback order, oldest first by publication date ({papers[pid]['published'][:4]}): {note}",
             "quote": first_sentence(papers[pid]["abstract"])}
            for n, pid in enumerate(ordered, start=1)]


def similarity_first(retrieved):
    return [h["paper_id"] for h in retrieved]


def build_request(messages):
    return dict(model=PROMPT["model"], max_tokens=PROMPT["max_tokens"], system=PROMPT["system"],
                messages=messages,
                output_config={"effort": PROMPT["effort"],
                               "format": {"type": "json_schema", "schema": PROMPT["schema"]}})


def parse_response(response):
    """Return (text, parsed steps or None, error or None)."""
    text = "".join(block.text for block in response.content if block.type == "text")
    if response.stop_reason != "end_turn":
        return text, None, f"The model stopped with stop_reason={response.stop_reason!r}."
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        return text, None, f"The response is not valid JSON: {exc}."
    if not isinstance(data, dict) or "steps" not in data:
        return text, None, "The JSON object has no 'steps' list."
    return text, data["steps"], None


def make_client():
    import anthropic
    return anthropic.Anthropic()


def save_run(record, attempts, run_label):
    label = run_label or f"adhoc/{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}_{hashlib.sha256(record['question'].encode()).hexdigest()[:8]}"
    path = RUNS / f"{label}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(record, attempts_detail=attempts), indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8")
    return path


def get_plan(question, *, use_cache=True, save_cache=True, record=True, run_label=None,
             retrieval="embedding", client=None, device="cpu"):
    """Return a plan record: question, retrieved papers, five ordered steps, and run metadata.

    Each step has step (int), paper_id (str), role, reason and quote, which is what the map viewer
    and part_a.plot_map accept. fallback is True when the oldest-first order was substituted.
    """
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Provide a nonempty question.")
    cache = load_cache()
    if use_cache and cache_key(question) in cache:
        return dict(cache[cache_key(question)], from_cache=True)
    papers = papers_by_id()
    retrieved = retrieve(question, retrieval, device=device)
    ids = [hit["paper_id"] for hit in retrieved]
    shown = presentation_order(question, ids)
    messages = [{"role": "user", "content": render_user(question, shown, papers)}]
    client = client or make_client()
    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    attempts, final = [], None
    for attempt in (1, 2):
        request = build_request(messages)
        try:
            response = client.messages.create(**request)
        except TypeError as exc:  # the SDK raises TypeError when it finds no credential at all
            if "authentication method" not in str(exc):
                raise
            raise SystemExit("No Anthropic credential found. In your own terminal run `ant auth login` or set "
                             "ANTHROPIC_API_KEY, then rerun this command.") from None
        text, steps, failure = parse_response(response)
        errors = [failure] if failure else validate(steps, ids, papers)
        attempts.append({"attempt": attempt, "request": request, "response": response.model_dump(mode="json"),
                         "text": text, "errors": errors})
        if not errors:
            final = clean_steps(steps)
            break
        if attempt == 1 and text.strip():
            feedback = PROMPT["retry_template"].format(errors="\n".join("- " + e for e in errors))
            messages = messages + [{"role": "assistant", "content": text}, {"role": "user", "content": feedback}]
    fallback = final is None
    if fallback:
        final = oldest_first(ids, papers, "the model's answer failed validation twice.")
    plan = {"question": normalize(question), "retrieval": retrieval, "retrieved": retrieved,
            "presented_order": shown, "steps": final, "fallback": fallback, "attempts": len(attempts),
            "model": PROMPT["model"], "effort": PROMPT["effort"], "prompt_version": PROMPT["version"],
            "prompt_sha256": PROMPT_SHA256, "timestamp": started, "from_cache": False}
    if record:
        save_run(plan, attempts, run_label)
    if save_cache:
        cache[cache_key(question)] = plan
        CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--no-cache", action="store_true", help="Call the model even if the question is cached.")
    parser.add_argument("--retrieval", default="embedding", choices=["embedding", "tfidf"])
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    plan = get_plan(args.question, use_cache=not args.no_cache, retrieval=args.retrieval, device=args.device)
    print(json.dumps(plan, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
