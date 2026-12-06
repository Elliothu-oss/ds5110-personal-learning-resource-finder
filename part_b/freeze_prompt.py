"""Freeze the prompt: record today's date in part_b/prompt.json so test questions can run.

    python part_b/freeze_prompt.py            # freeze version as it stands
    python part_b/freeze_prompt.py --unfreeze # start a new version before changing the prompt
"""
import argparse
import datetime as dt
import json
from pathlib import Path

PROMPT_FILE = Path(__file__).resolve().parent / "prompt.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unfreeze", action="store_true")
    args = parser.parse_args()
    prompt = json.loads(PROMPT_FILE.read_text(encoding="utf-8"))
    if args.unfreeze:
        prompt["version"] += 1
        prompt["frozen_on"] = None
        print(f"Prompt version {prompt['version']} is open for editing. Delete part_b/runs/dev and part_b/runs/test before rerunning.")
    elif prompt.get("frozen_on"):
        raise SystemExit(f"Prompt version {prompt['version']} is already frozen since {prompt['frozen_on']}.")
    else:
        prompt["frozen_on"] = dt.date.today().isoformat()
        print(f"Prompt version {prompt['version']} frozen on {prompt['frozen_on']}.")
    PROMPT_FILE.write_text(json.dumps(prompt, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
