"""Offline checks of the plan logic with a stub model: validation, retry, fallback and cache.

    python part_b/test_plan.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import part_b.plan as plan  # noqa: E402

PAPERS = plan.papers_by_id()
IDS = ["2302.04761", "2311.12983", "2308.08155", "2212.09597", "2307.13854"]  # the demo retrieval
QUESTION = "Stub question about building an AI agent"


class Block:
    def __init__(self, text):
        self.type, self.text = "text", text


class Response:
    def __init__(self, text, stop_reason="end_turn"):
        self.content, self.stop_reason = [Block(text)], stop_reason

    def model_dump(self, mode="json"):
        return {"content": [{"type": "text", "text": self.content[0].text}], "stop_reason": self.stop_reason}


class StubMessages:
    def __init__(self, answers):
        self.answers, self.requests = list(answers), []

    def create(self, **request):
        self.requests.append(request)
        return self.answers.pop(0)


class StubClient:
    def __init__(self, answers):
        self.messages = StubMessages(answers)


def good_steps(order):
    roles = ["theory", "method", "method", "application", "application"]
    return [{"step": n, "paper_id": pid, "role": roles[n - 1], "reason": f"Read {pid} at step {n}.",
             "quote": plan.first_sentence(PAPERS[pid]["abstract"])} for n, pid in enumerate(order, start=1)]


def viewer_valid(steps):
    """Python port of the checks in Landscape.html so plans load in the map without errors."""
    assert len(steps) == 5 and all(s["paper_id"] in PAPERS for s in steps), "five known IDs"
    assert len({s["paper_id"] for s in steps}) == 5, "distinct IDs"
    assert sorted(s["step"] for s in steps) == [1, 2, 3, 4, 5], "steps 1-5"
    for s in steps:
        assert all(isinstance(s[k], str) and s[k].strip() for k in ("role", "reason", "quote")), "nonempty fields"
        assert s["quote"] in PAPERS[s["paper_id"]]["abstract"], "quote in abstract"


def run(answers):
    plan.retrieve = lambda question, method="embedding", k=5, device="cpu": [{"paper_id": i, "score": 1.0} for i in IDS]
    client = StubClient(answers)
    result = plan.get_plan(QUESTION, use_cache=False, save_cache=False, record=False, client=client)
    return result, client.messages.requests


def main():
    order = IDS[::-1]
    valid = json.dumps({"steps": good_steps(order)})
    broken = good_steps(order)
    broken[0]["quote"] = "this text is not in the abstract"
    broken[1]["paper_id"] = broken[2]["paper_id"]
    invalid = json.dumps({"steps": broken})

    result, requests = run([Response(valid)])
    assert not result["fallback"] and result["attempts"] == 1 and len(requests) == 1
    assert [s["paper_id"] for s in result["steps"]] == order
    assert requests[0]["output_config"]["format"]["type"] == "json_schema"
    assert requests[0]["messages"][0]["content"].startswith("Question: " + QUESTION)
    viewer_valid(result["steps"])
    print("1. valid first answer: accepted")

    result, requests = run([Response(invalid), Response(valid)])
    assert not result["fallback"] and result["attempts"] == 2 and len(requests) == 2
    retry = requests[1]["messages"]
    assert retry[1]["role"] == "assistant" and retry[2]["role"] == "user"
    assert "not an exact substring" in retry[2]["content"] and "exactly once" in retry[2]["content"]
    viewer_valid(result["steps"])
    print("2. invalid then valid: retried once with the validation errors")

    result, requests = run([Response(invalid), Response("not json at all")])
    assert result["fallback"] and result["attempts"] == 2
    dates = [PAPERS[s["paper_id"]]["published"] for s in result["steps"]]
    assert dates == sorted(dates) and all(s["role"] == plan.FALLBACK_ROLE for s in result["steps"])
    assert all(s["reason"].startswith("Fallback order, oldest first") for s in result["steps"])
    viewer_valid(result["steps"])
    print("3. invalid twice: labeled oldest-first fallback that still loads in the viewer")

    result, requests = run([Response(valid, stop_reason="max_tokens"), Response(valid)])
    assert not result["fallback"] and result["attempts"] == 2 and len(requests[1]["messages"]) == 3
    print("4. truncated answer: counted as invalid and retried")

    errors = plan.validate(good_steps(order), IDS, PAPERS)
    assert errors == [], errors
    steps = good_steps(order)
    steps[3]["role"] = "survey"
    steps[4]["step"] = 4
    errors = plan.validate(steps, IDS, PAPERS)
    assert len(errors) == 2 and "Step numbers" in errors[0] and "role must be" in errors[1], errors
    print("5. validate(): catches bad roles and duplicate step numbers")

    assert plan.presentation_order(QUESTION, IDS) == plan.presentation_order(QUESTION + "  ", IDS)
    assert sorted(plan.presentation_order(QUESTION, IDS)) == sorted(IDS)
    print("6. presentation order: deterministic permutation of the retrieved IDs")
    print("All plan checks passed.")


if __name__ == "__main__":
    main()
