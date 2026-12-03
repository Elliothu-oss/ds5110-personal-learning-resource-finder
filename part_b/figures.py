"""Figures for the Direction section: search precision, order agreement, and a backup of the demo map.

Reads metrics.json and cache.json. Figures that need model runs or human ratings are skipped until
those exist.

    python part_b/figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from shared.encoder import read_papers  # noqa: E402

FIG = HERE / "figures"
SERIES = {"tfidf": ("TF-IDF", "#257de0"), "embedding": ("Embedding", "#f47230")}  # validated slots 1-2
BAR = "#257de0"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
MAP_PALETTE = ["#126a65", "#b75040", "#6958a6", "#9a650e", "#3975ad"]  # Yanglin's cluster colors, as in Landscape.html
DEMO = "I want to learn how to build an AI agent"


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, length=0, labelsize=9)
    ax.grid(axis="x" if ax.get_xlim()[1] <= 1.05 and len(ax.get_xticks()) else "y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def pct(value):
    return f"{100 * value:.0f}%"


def search_figure(metrics):
    test = metrics["search"]["test"]
    human = metrics["search"]["human_precision_at_3"]
    groups = [("Topic precision\nat 3", {m: test["topic_precision_at_3"][m] for m in SERIES}),
              ("Topic precision\nat 5", {m: test["topic_precision_at_5"][m] for m in SERIES})]
    if human["n_questions"]:
        groups.append((f"Human precision\nat 3 (n={human['n_questions']})", {m: human[m] for m in SERIES}))
    fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=160)
    width = 0.22
    for k, (method, (label, color)) in enumerate(SERIES.items()):
        xs = [i + (k - 0.5) * (width + 0.03) for i in range(len(groups))]
        ys = [values[method] for _, values in groups]
        ax.bar(xs, ys, width=width, color=color, label=label, linewidth=0)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.02, pct(y), ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(groups)), [g for g, _ in groups])
    ax.set_ylim(0, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="y", color=GRID, linewidth=1)
    style(ax)
    ax.set_title(f"Search precision on the {test['n_questions']} test questions", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "search_precision.png")
    plt.close(fig)
    return "search_precision.png"


def agreement_figure(metrics):
    plans = metrics["plans"]
    rep, base, human = plans["repeatability_test"], plans["baseline_coincidence_test"], plans["human_order_agreement"]
    if not rep["n_questions"]:
        return None
    rows = []
    if human["n_questions"]:
        n = f"{human['n_questions']} questions, {human['n_raters']} rater{'s' if human['n_raters'] != 1 else ''}"
        rows += [(f"LLM plan vs human order ({n})", human["pooled"]["llm_run1"]),
                 ("Oldest-first vs human order", human["pooled"]["oldest_first"]),
                 ("Similarity-first vs human order", human["pooled"]["similarity_first"]),
                 ("Random order vs human order", human["pooled"]["random"])]
    ai = human.get("ai_raters", {"n_questions": 0})
    if ai["n_questions"]:
        n = f"{ai['n_questions']} questions, {ai['n_raters']} rater{'s' if ai['n_raters'] != 1 else ''}"
        rows += [(f"LLM plan vs AI reference order ({n})", ai["pooled"]["llm_run1"]),
                 ("Oldest-first vs AI reference order", ai["pooled"]["oldest_first"]),
                 ("Similarity-first vs AI reference order", ai["pooled"]["similarity_first"]),
                 ("Random order vs AI reference order", ai["pooled"]["random"])]
    rows += [(f"LLM run vs LLM run ({rep['n_questions']} questions, 3 runs)", rep["pairwise_order_agreement"]),
             ("LLM plan vs oldest-first", base["agreement_with_oldest_first"]),
             ("LLM plan vs similarity-first", base["agreement_with_similarity_first"])]
    fig, ax = plt.subplots(figsize=(8.6, 0.5 * len(rows) + 1.5), dpi=160)
    ys = list(range(len(rows)))[::-1]
    ax.barh(ys, [v for _, v in rows], height=0.5, color=BAR, linewidth=0)
    for y, (_, v) in zip(ys, rows):
        ax.text(v + 0.01, y, pct(v), va="center", fontsize=9, color=INK)
    ax.axvline(0.5, color=MUTED, linewidth=1)
    ax.set_ylim(-0.6, len(rows) - 0.05)
    ax.text(0.5, len(rows) - 0.35, "chance (50%)", fontsize=8, color=MUTED, ha="center", va="center",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    ax.set_yticks(ys, [label for label, _ in rows])
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", color=GRID, linewidth=1)
    style(ax)
    ax.set_title("Pairwise order agreement" + '\n' + "share of the ten paper pairs placed the same way",
                 loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / "order_agreement.png")
    plt.close(fig)
    return "order_agreement.png"


def demo_map_figure():
    cache_path = HERE / "cache.json"
    if not cache_path.is_file():
        return None
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    plan = cache.get(" ".join(DEMO.split()).casefold())
    if not plan:
        return None
    papers = {p["paper_id"]: p for p in read_papers()}
    with (ROOT / "part_a" / "map.csv").open(encoding="utf-8", newline="") as f:
        coords = {r["paper_id"]: r for r in csv.DictReader(f)}
    steps = sorted(plan["steps"], key=lambda s: s["step"])
    fig, ax = plt.subplots(figsize=(7.6, 6.2), dpi=160)
    for cluster in sorted({int(r["cluster_id"]) for r in coords.values()}):
        group = [r for r in coords.values() if int(r["cluster_id"]) == cluster]
        ax.scatter([float(r["x"]) for r in group], [float(r["y"]) for r in group], s=22,
                   color=MAP_PALETTE[cluster], alpha=0.7, linewidths=0, label=group[0]["cluster_name"])
    for s in steps:
        r = coords[s["paper_id"]]
        ax.scatter(float(r["x"]), float(r["y"]), s=260, color=INK, edgecolors="white", linewidths=1.5, zorder=3)
        ax.text(float(r["x"]), float(r["y"]), str(s["step"]), color="white", ha="center", va="center",
                fontsize=9, fontweight="bold", zorder=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color(GRID)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"Reading plan on the UMAP map: \u201c{DEMO}\u201d", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3)
    lines = [f"{s['step']}. {papers[s['paper_id']]['title']} ({papers[s['paper_id']]['published'][:4]}) \u00b7 {s['role']}"
             for s in steps]
    fig.text(0.02, 0.01, "\n".join(lines), fontsize=8, color=INK, va="bottom")
    fig.subplots_adjust(bottom=0.27, top=0.94, left=0.03, right=0.97)
    fig.savefig(FIG / "demo_plan_map.png")
    plt.close(fig)
    return "demo_plan_map.png"


def main():
    FIG.mkdir(exist_ok=True)
    metrics = json.loads((HERE / "metrics.json").read_text(encoding="utf-8"))
    made = [search_figure(metrics), agreement_figure(metrics), demo_map_figure()]
    print("Wrote: " + ", ".join(m for m in made if m))
    if not made[1]:
        print("Skipped order_agreement.png: no test runs in metrics.json yet.")
    if not made[2]:
        print("Skipped demo_plan_map.png: the demo question is not in cache.json yet.")


if __name__ == "__main__":
    main()
