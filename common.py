"""Date, modele și utilitare comune pentru tot proiectul."""
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms as T

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # statistici ImageNet
PRETRAINED = {"resnet50", "vit_pretrained"}
MODEL_NAMES = ["cnn", "resnet50", "vit_scratch", "vit_pretrained"]


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if False and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_transforms(size: int):
    train = T.Compose([
        T.RandomResizedCrop(size, scale=(0.7, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomRotation(10),
        T.ColorJitter(0.2, 0.2, 0.2),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    evaluate = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])
    return train, evaluate


def get_loaders(data_dir, size=224, bs=64, seed=42, val_frac=0.15, workers=4, subset=1.0):
    """Train/val sunt tăiate din seg_train; test (seg_test) se folosește doar la final.
    `subset` < 1 e doar pentru teste rapide."""
    root = Path(data_dir)
    train_root = root / "seg_train" / "seg_train"
    test_root = root / "seg_test" / "seg_test"
    tr_tf, ev_tf = make_transforms(size)
    aug = datasets.ImageFolder(train_root, tr_tf)      # cu augmentare
    plain = datasets.ImageFolder(train_root, ev_tf)    # fără augmentare (validare)
    test = datasets.ImageFolder(test_root, ev_tf)
    assert aug.classes == CLASSES, f"Clase neașteptate: {aug.classes}"

    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(aug), generator=g).tolist()
    perm = perm[: int(len(perm) * subset)]
    n_val = int(len(perm) * val_frac)
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    test_idx = list(range(0, len(test), max(1, round(1 / subset))))

    kw = dict(batch_size=bs, num_workers=workers, pin_memory=torch.cuda.is_available())
    train_dl = DataLoader(Subset(aug, train_idx), shuffle=True, drop_last=True, **kw)
    val_dl = DataLoader(Subset(plain, val_idx), **kw)
    test_dl = DataLoader(Subset(test, test_idx), **kw)
    return train_dl, val_dl, test_dl


class Net(nn.Module):
    """backbone -> embedding -> dropout -> linear. `embed` e folosit la t-SNE/UMAP."""

    def __init__(self, backbone, dim, n_classes=len(CLASSES), drop=0.3):
        super().__init__()
        self.backbone = backbone
        self.drop = nn.Dropout(drop)
        self.head = nn.Linear(dim, n_classes)

    def embed(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.drop(self.embed(x)))


def _block(i, o):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
        nn.MaxPool2d(2),
    )


def build_model(name: str, load_weights: bool = True) -> Net:
    """name: cnn | resnet50 | vit_scratch | vit_pretrained.
    load_weights=False nu descarcă ponderi ImageNet (folosit în app, unde încărcăm checkpoint-ul)."""
    use_w = load_weights and name in PRETRAINED
    if name == "cnn":
        feats = nn.Sequential(_block(3, 32), _block(32, 64), _block(64, 128), _block(128, 256))
        backbone = nn.Sequential(feats, nn.AdaptiveAvgPool2d(1), nn.Flatten())
        return Net(backbone, 256)
    if name == "resnet50":
        m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if use_w else None)
        m.fc = nn.Identity()
        return Net(m, 2048)
    if name == "vit_pretrained":
        m = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1 if use_w else None)
        m.heads = nn.Identity()
        return Net(m, 768)
    if name == "vit_scratch":  # ViT mic, antrenat de la zero
        m = models.VisionTransformer(image_size=224, patch_size=16, num_layers=6, num_heads=6,
                                     hidden_dim=384, mlp_dim=1536, dropout=0.1, num_classes=len(CLASSES))
        m.heads = nn.Identity()
        return Net(m, 384)
    raise ValueError(name)


def count_params(model):
    return sum(p.numel() for p in model.parameters())


LABELS = {"cnn": "CNN de la zero", "resnet50": "ResNet50 (transfer)",
          "vit_scratch": "ViT de la zero", "vit_pretrained": "ViT-B/16 (preantrenat)"}
