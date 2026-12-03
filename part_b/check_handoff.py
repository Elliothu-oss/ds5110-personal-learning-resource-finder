"""Merge check: confirm plans.json loads in the map viewer and in part_a.plot_map.

Runs the viewer's own valid() function from Landscape.html under Node.js against every plan, then
builds the Plotly figure for the demo question. Exit status 1 on any failure.

    python part_b/check_handoff.py
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import read_papers  # noqa: E402

DEMO = "I want to learn how to build an AI agent"


def viewer_function():
    html = (ROOT / "Landscape.html").read_text(encoding="utf-8")
    match = re.search(r"function valid\(input\)\{[\s\S]*?\n\}\n(?=function render)", html)
    if not match:
        raise SystemExit("Could not find valid() in Landscape.html.")
    return match.group(0)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plans", default=str(HERE / "plans.json"))
    parser.add_argument("--cache", default=str(HERE / "cache.json"))
    args = parser.parse_args()
    plans = json.loads(Path(args.plans).read_text(encoding="utf-8"))
    failures = 0
    node = shutil.which("node")
    if node:
        with tempfile.TemporaryDirectory() as tmp:
            script = Path(tmp) / "check.js"
            script.write_text(
                "const fs=require('fs');const papers=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));"
                "const byId=new Map(papers.map(p=>[p.paper_id,p]));\n" + viewer_function() +
                "const plans=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));let bad=0;"
                "for(const [q,steps] of Object.entries(plans)){try{valid(steps)}catch(e){bad++;console.log(q+': '+e.message)}}"
                "console.log('viewer valid() accepted '+(Object.keys(plans).length-bad)+' of '+Object.keys(plans).length+' plans');"
                "process.exit(bad?1:0)", encoding="utf-8")
            papers = Path(tmp) / "papers.json"
            papers.write_text(json.dumps(read_papers()), encoding="utf-8")
            result = subprocess.run([node, str(script), str(papers), args.plans],
                                    capture_output=True, text=True)
            print(result.stdout.strip() or result.stderr.strip())
            failures += result.returncode != 0
    else:
        print("Node.js not found; skipped the viewer's JavaScript check.")
    try:
        from part_a.plot_map import plot_map
        cache = json.loads(Path(args.cache).read_text(encoding="utf-8"))
        demo = cache[" ".join(DEMO.split()).casefold()]
        ids = [s["paper_id"] for s in sorted(demo["steps"], key=lambda s: s["step"])]
        figure = plot_map(ids, order=ids)
        selected = [t for t in figure.data if t.name == "Selected order"][0]
        assert list(selected.text) == ["1", "2", "3", "4", "5"] and [c[0] for c in selected.customdata] == ids
        print(f"plot_map built the demo figure with steps {' > '.join(ids)}.")
    except Exception as exc:  # plotly missing, cache missing, or a wrong order
        print(f"plot_map check failed: {type(exc).__name__}: {exc}")
        failures += 1
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
