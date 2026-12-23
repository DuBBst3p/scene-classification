"""t-SNE și UMAP pe embedding-urile din penultimul strat, pe setul de test.
  python embeddings.py --models cnn resnet50 vit_pretrained
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import umap
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from common import CLASSES, LABELS, build_model, get_device, get_loaders, set_seed

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["cnn", "resnet50", "vit_pretrained"])
ap.add_argument("--data", default="data")
ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
set_seed(a.seed)
dev = get_device()
Path("figures").mkdir(exist_ok=True)

data = {}
for name in a.models:
    ck = torch.load(f"checkpoints/{name}_s{a.seed}.pt", map_location="cpu")
    m = build_model(name, load_weights=False)
    m.load_state_dict(ck["state"]); m.eval().to(dev)
    _, _, test_dl = get_loaders(a.data, ck["size"], seed=a.seed)
    E, Y, P = [], [], []
    with torch.no_grad():
        for x, y in test_dl:
            x = x.to(dev)
            E.append(m.embed(x).cpu()); P.append(m(x).argmax(1).cpu()); Y.append(y)
    E, Y, P = torch.cat(E).numpy(), torch.cat(Y).numpy(), torch.cat(P).numpy()
    Z50 = PCA(50, random_state=a.seed).fit_transform(E)  # accelerează și stabilizează t-SNE
    data[name] = dict(
        y=Y, wrong=Y != P,
        tsne=TSNE(2, perplexity=30, init="pca", random_state=a.seed).fit_transform(Z50),
        umap=umap.UMAP(n_neighbors=15, min_dist=0.1, random_state=a.seed).fit_transform(Z50),
        sil=float(silhouette_score(E, Y)),
    )
    print(f"{name}: silhouette (spațiul original) = {data[name]['sil']:.3f}")

for method in ("tsne", "umap"):
    fig, axes = plt.subplots(1, len(a.models), figsize=(5.5 * len(a.models), 5), squeeze=False)
    for ax, name in zip(axes[0], a.models):
        d = data[name]; xy = d[method]
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=d["y"], cmap="tab10", vmin=0, vmax=9, s=6, alpha=0.7)
        ax.scatter(xy[d["wrong"], 0], xy[d["wrong"], 1], marker="x", c="k", s=18, linewidths=0.7)
        ax.set_title(f"{LABELS[name]}\nsilhouette={d['sil']:.2f}", fontsize=10); ax.set_xticks([]); ax.set_yticks([])
    handles = [plt.Line2D([], [], marker="o", ls="", color=plt.cm.tab10(i / 9), label=c) for i, c in enumerate(CLASSES)]
    handles.append(plt.Line2D([], [], marker="x", ls="", color="k", label="clasificat greșit"))
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False)
    plt.tight_layout(rect=(0, 0.06, 1, 1)); plt.savefig(f"figures/{method}.png", dpi=150); plt.close()

Path("results/silhouette.json").write_text(json.dumps({n: d["sil"] for n, d in data.items()}, indent=2))
print("Salvat: figures/tsne.png, figures/umap.png")
