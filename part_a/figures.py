"""Generate stand-alone figures from saved coordinates and measurements."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
INK = "#19353c"
COLORS = ["#126a65", "#b75040", "#6958a6", "#9a650e", "#3975ad"]
methods = ["PCA", "t-SNE", "UMAP"]

def main():
    rows = list(csv.DictReader((HERE / "all_maps.csv").open(encoding="utf-8")))
    metrics = json.loads((HERE / "metrics.json").read_text())
    plt.rcParams.update({"font.family":"DejaVu Sans","text.color":INK,"axes.labelcolor":INK,
                         "xtick.color":INK,"ytick.color":INK,"axes.spines.top":False,"axes.spines.right":False})
    fig, axes = plt.subplots(1,3,figsize=(13,4.6))
    for ax, method in zip(axes, methods):
        data = [r for r in rows if r["method"] == method]
        ax.scatter([float(r["x"]) for r in data],[float(r["y"]) for r in data],
                   c=[COLORS[int(r["cluster_id"])] for r in data],s=38,alpha=.85,edgecolors="white",linewidths=.4)
        ax.set_aspect("equal", adjustable="datalim")
        ax.set_title(method,loc="left",weight="bold",color=INK,fontsize=15)
        ax.axis("off")
    handles = [Line2D([],[],marker="o",linestyle="",color=COLORS[int(i)],label=name)
               for i,name in metrics["cluster_terms"].items()]
    fig.legend(handles=handles,loc="lower center",ncol=3,frameon=False,fontsize=9)
    fig.subplots_adjust(bottom=.18,wspace=.10,left=.02,right=.98)
    fig.savefig(HERE/"figures"/"three_maps.png",dpi=190,facecolor="white",bbox_inches="tight")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.5,3.3))
    keys=["neighbor_recall_at_10","topic_accuracy_at_5","stability_at_10"]
    pos=np.arange(3)
    for j,method in enumerate(methods):
        vals=[metrics["methods"][method]["mean"][k]*100 for k in keys]
        bars=ax.barh(pos+(j-1)*.23,vals,height=.21,color=["#a6bcb7","#667b98","#126a65"][j],label=method)
        ax.bar_label(bars,fmt="%.0f%%",padding=4,fontsize=8)
    ax.set_yticks(pos,["True neighbors kept","Topic agreement","Neighbors across runs"])
    ax.set_xlim(0,115);ax.set_xticks([0,25,50,75,100],["0%","25%","50%","75%","100%"])
    ax.invert_yaxis();ax.legend(frameon=False,ncol=3,loc="upper center",bbox_to_anchor=(.5,1.16))
    ax.spines[["left","bottom"]].set_visible(False);ax.tick_params(length=0)
    fig.tight_layout();fig.savefig(HERE/"figures"/"map_measures.png",dpi=190,bbox_inches="tight");plt.close(fig)

if __name__ == "__main__":
    main()
