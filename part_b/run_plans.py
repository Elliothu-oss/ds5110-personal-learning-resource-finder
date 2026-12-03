"""Run the frozen prompt over the question set and keep every answer for the offline demo and the evaluation.

    python part_b/run_plans.py --split dev --label dev-v1   # prompt development: records only
    python part_b/run_plans.py --split dev                  # frozen prompt: records, cache and plans.json
    python part_b/run_plans.py --split test --runs 3        # frozen prompt, three runs per test question

Finished runs are skipped, so an interrupted batch can be resumed.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from part_b.plan import PROMPT, RUNS, get_plan, make_client  # noqa: E402
from part_b.search import read_questions  # noqa: E402


def write_plans_json():
    """plans.json maps each question ID to the five steps of its first run, for the map viewer."""
    plans = {}
    for q in read_questions():
        path = RUNS / q["split"] / f"{q['q_id']}_r1.json"
        if path.is_file():
            plans[q["q_id"]] = json.loads(path.read_text(encoding="utf-8"))["steps"]
    (HERE / "plans.json").write_text(json.dumps(plans, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return plans


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["dev", "test"], required=True)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--label", help="Record under runs/<label> only, without touching cache.json or plans.json.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.split == "test" and not PROMPT.get("frozen_on"):
        raise SystemExit("Set frozen_on in part_b/prompt.json before running test questions.")
    tuning = args.label is not None
    label = args.label or args.split
    questions = [q for q in read_questions() if q["split"] == args.split]
    client = make_client()
    for q in questions:
        for run in range(1, args.runs + 1):
            name = f"{label}/{q['q_id']}_r{run}"
            if (RUNS / f"{name}.json").is_file():
                print(f"{name}: already recorded")
                continue
            plan = get_plan(q["question"], use_cache=False, save_cache=not tuning and run == 1,
                            run_label=name, client=client, device=args.device)
            order = " > ".join(s["paper_id"] for s in plan["steps"])
            print(f"{name}: {'FALLBACK' if plan['fallback'] else 'valid'} after {plan['attempts']} attempt(s): {order}")
    if not tuning:
        plans = write_plans_json()
        print(f"plans.json holds {len(plans)} questions.")


if __name__ == "__main__":
    main()
