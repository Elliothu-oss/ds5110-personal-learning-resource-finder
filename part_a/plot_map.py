"""Python integration: plot_map(paper_ids, order) returns a Plotly figure."""
import csv
import json
from pathlib import Path
from html import escape

HERE = Path(__file__).resolve().parent
PALETTE = ["#126a65", "#b75040", "#6958a6", "#9a650e", "#3975ad"]

def records(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))

def ordered_ids(paper_ids, order=None):
    ids = list(paper_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate paper ID.")
    if order is None:
        return ids
    order = list(order)
    if all(type(x) is int for x in order) and sorted(order) == list(range(1, len(ids) + 1)):
        return [paper for _, paper in sorted(zip(order, ids))]
    if len(order) == len(ids) and set(order) == set(ids):
        return order
    raise ValueError("Order must contain the same IDs in reading order, or one rank per input ID.")

def plot_map(paper_ids=(), order=None, method="UMAP"):
    import plotly.graph_objects as go
    papers = {r["paper_id"]:r for r in records(HERE.parent / "shared" / "papers.csv")}
    data = [r for r in records(HERE / "all_maps.csv") if r["method"] == method]
    if not data:
        raise ValueError(f"Unknown projection {method}")
    wanted = ordered_ids(paper_ids, order)
    if any(p not in papers for p in wanted):
        raise ValueError("Unknown paper ID.")
    fig = go.Figure()
    for name in sorted({r["cluster_name"] for r in data}):
        group = [r for r in data if r["cluster_name"] == name]
        ps = [papers[r["paper_id"]] for r in group]
        fig.add_scatter(x=[float(r["x"]) for r in group], y=[float(r["y"]) for r in group],
                        name=name, mode="markers", marker=dict(size=9, color=PALETTE[int(group[0]["cluster_id"])]),
                        customdata=[[p["paper_id"],p["url"]] for p in ps],
                        text=[escape(p["title"])+" ("+p["published"][:4]+")" for p in ps],
                        hovertemplate="%{text}<extra></extra>")
    keyed = {r["paper_id"]:r for r in data}
    if wanted:
        fig.add_scatter(x=[float(keyed[i]["x"]) for i in wanted], y=[float(keyed[i]["y"]) for i in wanted],
                        name="Selected order", mode="markers+text", marker=dict(size=22, color="#152e36"),
                        text=[str(i+1) for i in range(len(wanted))], textposition="middle center",
                        textfont=dict(color="white"), customdata=[[i,papers[i]["url"]] for i in wanted],
                        hovertext=[escape(papers[i]["title"]) for i in wanted], hovertemplate="%{hovertext}<extra></extra>")
    fig.update_layout(template="simple_white", title=method+" paper map", yaxis_scaleanchor="x",
                      xaxis_visible=False, yaxis_visible=False, legend=dict(orientation="h"))
    return fig

def build_html():
    data = {"papers":records(HERE.parent/"shared"/"papers.csv"),"coords":records(HERE/"all_maps.csv"),
            "queries":json.loads((HERE/"practice_retrieval.json").read_text()),
            "metrics":json.loads((HERE/"metrics.json").read_text())}
    payload = json.dumps(data, ensure_ascii=False).replace("<","\\u003c")
    template = (HERE/"viewer.html").read_text(encoding="utf-8")
    (HERE.parent/"Landscape.html").write_text(template.replace("__LANDSCAPE_DATA__",payload), encoding="utf-8")

if __name__ == "__main__":
    build_html()
