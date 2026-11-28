"""Generate publication figures from saved results, never from invented values."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).parent
figdir = ROOT / "paper/figures"
figdir.mkdir(parents=True, exist_ok=True)
data = json.loads((ROOT / "results/ogb.json").read_text())

plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig, ax = plt.subplots(figsize=(3.3, 2.9))
ax.set_xlim(0, 3.3)
ax.set_ylim(0, 3.5)
ax.axis("off")

def box(x, y, w, h, label, color):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.07", linewidth=.8,
                       edgecolor="#253247", facecolor=color)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, label, ha="center", va="center", fontsize=7)

def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2), arrowstyle="-|>",
                                 mutation_scale=9, linewidth=.9, color="#253247"))

box(.13,2.72,1.25,.55,"Draft + 3 refs\n(128-D)","#dceaf7")
box(1.92,2.72,1.25,.55,"Training graph\n(30.4M edges)","#dceaf7")
box(.13,1.65,1.25,.55,"Text cosine", "#e2f2e5")
box(1.92,1.65,1.25,.55,"Co-citation /\ntrain degree", "#e2f2e5")
box(.67,.72,1.95,.55,"Validation-tuned fusion", "#fff0d6")
box(.67,.02,1.95,.42,"Rank 1,001 fixed candidates","#f5dfdf")
arrow(.755,2.65,.755,2.25); arrow(2.55,2.65,2.55,2.25)
arrow(.755,1.59,1.2,1.32); arrow(2.55,1.59,2.1,1.32)
arrow(1.65,.65,1.65,.47)
fig.savefig(figdir / "pipeline.pdf", bbox_inches="tight")
plt.close(fig)

methods = ["MostPop", "Text", "Text+raw", "Text+corrected"]
labels = ["Pop", "Text", "Raw", "Corrected"]
fig, ax = plt.subplots(figsize=(3.3, 2.25))
x = np.arange(4)
w = .37
allvals = [data["test"][m]["ndcg10"] for m in methods]
lowvals = [data["slices"]["degree_0_2"]["metrics"][m]["ndcg10"] for m in methods]
bars1 = ax.bar(x-w/2, allvals, w, color="#307a57", label="All (n=2,000)")
bars2 = ax.bar(x+w/2, lowvals, w, color="#d19a3e", label="Low degree (n=252)")
ax.set_xticks(x, labels)
ax.set_ylim(0,.85)
ax.set_ylabel("NDCG@10")
ax.legend(fontsize=6, frameon=False, loc="upper left")
ax.grid(axis="y",alpha=.2)
ax.set_axisbelow(True)
for bar in [*bars1,*bars2]:
    v=bar.get_height()
    ax.text(bar.get_x()+bar.get_width()/2,v+.012,f"{v:.2f}",ha="center",fontsize=6)
fig.tight_layout()
fig.savefig(figdir / "performance.pdf", bbox_inches="tight")
