"""Run the whole Direction pipeline once an Anthropic credential is available.

    python part_b/run_all.py

Steps: development run for inspection (runs/dev-v<version>), freeze the prompt if it is not frozen
yet, final development run, three runs of every test question, metrics, figures, report tables and
the merge check. Finished runs are skipped, so the command can be rerun after an interruption.
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(*args):
    print("\n$ python " + " ".join(args), flush=True)
    subprocess.run([PY, *[str(HERE / args[0]), *args[1:]]], check=True)


def main():
    prompt = json.loads((HERE / "prompt.json").read_text(encoding="utf-8"))
    if not prompt.get("frozen_on"):
        run("run_plans.py", "--split", "dev", "--label", f"dev-v{prompt['version']}")
        print("\nInspect runs/dev-v%d/*.json. To change the prompt, stop now, edit prompt.json and rerun." % prompt["version"])
        run("freeze_prompt.py")
    run("run_plans.py", "--split", "dev")
    run("run_plans.py", "--split", "test", "--runs", "3")
    run("evaluate.py")
    run("figures.py")
    run("render_results.py")
    run("check_handoff.py")


if __name__ == "__main__":
    main()
