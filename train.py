"""Antrenare + evaluare. Exemple:
  python train.py --model cnn
  python train.py --model resnet50
  python train.py --model vit_scratch --epochs 40
  python train.py --model vit_pretrained
"""
import argparse
import copy
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from common import (CLASSES, MODEL_NAMES, PRETRAINED, build_model, count_params,
                    get_device, get_loaders, set_seed)


def run_epoch(model, loader, dev, crit, opt=None, sched=None, scaler=None, freeze_backbone=False):
    train = opt is not None
    model.train(train)
    if train and freeze_backbone:
        model.backbone.eval()  # păstrăm statisticile BN ale backbone-ului înghețat
    n = correct = 0
    loss_sum = 0.0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(device_type=dev.type, enabled=dev.type == "cuda"):
                out = model(x)
                loss = crit(out, y)
            if train:
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                if sched:
                    sched.step()
            n += y.size(0)
            loss_sum += loss.item() * y.size(0)
            correct += (out.argmax(1) == y).sum().item()
    return loss_sum / n, correct / n


@torch.no_grad()
def predict(model, loader, dev):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(dev)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=MODEL_NAMES)
    ap.add_argument("--data", default="data")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=25, help="doar pentru modele de la zero")
    ap.add_argument("--head-epochs", type=int, default=3, help="faza 1 (backbone înghețat)")
    ap.add_argument("--ft-epochs", type=int, default=7, help="faza 2 (fine-tuning complet)")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subset", type=float, default=1.0, help="<1 doar pentru teste rapide")
    a = ap.parse_args()

    set_seed(a.seed)
    dev = get_device()
    train_dl, val_dl, test_dl = get_loaders(a.data, a.size, a.bs, a.seed, workers=a.workers, subset=a.subset)
    model = build_model(a.model).to(dev)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    is_vit = a.model.startswith("vit")

    # (nume fază, nr. epoci, lr, backbone înghețat?)
    if a.model in PRETRAINED:
        ft_lr = 3e-5 if is_vit else 1e-4
        stages = [("head", a.head_epochs, a.lr or 1e-3, True), ("finetune", a.ft_epochs, ft_lr, False)]
    else:
        stages = [("scratch", a.epochs, a.lr or (3e-4 if is_vit else 1e-3), False)]

    history, best_val, best_state, ep = [], 0.0, None, 0
    t0 = time.time()
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    for stage, n_ep, lr, freeze in stages:
        for p in model.backbone.parameters():
            p.requires_grad = not freeze
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.05 if is_vit else 1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_ep * len(train_dl)))
        for _ in range(n_ep):
            ep += 1
            tl, ta = run_epoch(model, train_dl, dev, crit, opt, sched, scaler, freeze)
            vl, va = run_epoch(model, val_dl, dev, crit)
            history.append(dict(epoch=ep, stage=stage, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
            print(f"[{stage}] ep {ep:02d} | train {tl:.3f}/{ta:.3f} | val {vl:.3f}/{va:.3f}", flush=True)
            if va > best_val:
                best_val, best_state = va, copy.deepcopy(model.state_dict())
    train_time = time.time() - t0

    model.load_state_dict(best_state)
    y, p = predict(model, test_dl, dev)
    rep = classification_report(y, p, target_names=CLASSES, output_dict=True, zero_division=0)
    result = dict(model=a.model, seed=a.seed, params=count_params(model), train_time_s=train_time,
                  best_val_acc=best_val, test_acc=rep["accuracy"], macro_f1=rep["macro avg"]["f1-score"],
                  report=rep, confusion=confusion_matrix(y, p).tolist(), history=history)
    tag = f"{a.model}_s{a.seed}"
    Path("results").mkdir(exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)
    Path(f"results/{tag}.json").write_text(json.dumps(result, indent=2))
    torch.save({"model": a.model, "size": a.size, "state": {k: v.cpu() for k, v in best_state.items()}},
               f"checkpoints/{tag}.pt")
    print(f"\nTEST acc = {result['test_acc']:.4f} | macro-F1 = {result['macro_f1']:.4f} | "
          f"params = {result['params']/1e6:.1f}M | timp = {train_time/60:.1f} min")


if __name__ == "__main__":
    main()
