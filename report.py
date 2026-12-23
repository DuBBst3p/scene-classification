"""Tabel comparativ, curbe de învățare și matrici de confuzie din results/*.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from common import CLASSES, LABELS

res = [json.loads(p.read_text()) for p in sorted(Path("results").glob("*_s*.json"))]
assert res, "Rulează mai întâi train.py"
Path("figures").mkdir(exist_ok=True)

lines = ["| Model | Parametri | Timp antrenare | Val acc | Test acc | Macro-F1 |", "|---|---|---|---|---|---|"]
for r in res:
    lines.append(f"| {LABELS[r['model']]} (seed {r['seed']}) | {r['params']/1e6:.1f}M | {r['train_time_s']/60:.1f} min | "
                 f"{r['best_val_acc']:.3f} | {r['test_acc']:.3f} | {r['macro_f1']:.3f} |")
lines += ["", "F1 pe clasă:", "", "| Model | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
for r in res:
    lines.append(f"| {LABELS[r['model']]} | " + " | ".join(f"{r['report'][c]['f1-score']:.3f}" for c in CLASSES) + " |")
Path("results/summary.md").write_text("\n".join(lines))
print("\n".join(lines))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for r in res:
    h = r["history"]
    ax[0].plot([e["epoch"] for e in h], [e["val_acc"] for e in h], label=LABELS[r["model"]])
    ax[1].plot([e["epoch"] for e in h], [e["train_loss"] for e in h], label=LABELS[r["model"]])
ax[0].set(title="Acuratețe validare", xlabel="epocă"); ax[1].set(title="Loss antrenare", xlabel="epocă")
ax[0].legend(); plt.tight_layout(); plt.savefig("figures/learning_curves.png", dpi=150); plt.close()

fig, axes = plt.subplots(1, len(res), figsize=(4.2 * len(res), 4), squeeze=False)
for a, r in zip(axes[0], res):
    cm = np.array(r["confusion"]); cm = cm / cm.sum(1, keepdims=True)
    a.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    a.set_xticks(range(6), CLASSES, rotation=60, ha="right"); a.set_yticks(range(6), CLASSES)
    a.set_title(LABELS[r["model"]], fontsize=10)
    for i in range(6):
        for j in range(6):
            a.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                   color="white" if cm[i, j] > 0.5 else "black")
plt.tight_layout(); plt.savefig("figures/confusion_matrices.png", dpi=150); plt.close()
print("Figuri salvate în figures/")
