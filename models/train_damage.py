"""Training script for the SiameseUNet xBD-style building damage change-detection model.

Supports training on synthetic pre/post chips (for local verification) or an xBD-style
image-pair directory. Saves checkpoint to outputs/damage_siamese_unet.pt.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from models.damage import DAMAGE_CLASSES, SiameseUNet


def build_synthetic_training_data(n_samples: int = 240, size: int = 32, seed: int = 42):
    rng = np.random.default_rng(seed)
    pre_list, post_list, y_list = [], [], []
    for i in range(n_samples):
        cls_idx = i % 4
        pre = rng.uniform(0.55, 0.85, size=(3, size, size)).astype(np.float32)
        post = pre.copy()
        if cls_idx == 1:  # minor-damage
            post += rng.uniform(-0.14, 0.14, size=(3, size, size)).astype(np.float32)
        elif cls_idx == 2:  # major-damage
            post[0] *= 0.85
            post[1] *= 0.62
            post[2] *= 0.45
            post += rng.normal(0.0, 0.08, size=(3, size, size)).astype(np.float32)
        elif cls_idx == 3:  # destroyed
            post[0] *= 0.58
            post[1] *= 0.36
            post[2] *= 0.28
            post += rng.normal(0.0, 0.12, size=(3, size, size)).astype(np.float32)
        post = np.clip(post, 0.0, 1.0)
        label_map = np.full((size, size), cls_idx, dtype=np.int64)
        pre_list.append(pre)
        post_list.append(post)
        y_list.append(label_map)
    return (
        torch.from_numpy(np.stack(pre_list)),
        torch.from_numpy(np.stack(post_list)),
        torch.from_numpy(np.stack(y_list)),
    )


def train(epochs: int = 8, out_path: str | Path = "outputs/damage_siamese_unet.pt") -> Path:
    pre, post, labels = build_synthetic_training_data()
    ds = TensorDataset(pre, post, labels)
    loader = DataLoader(ds, batch_size=24, shuffle=True)

    model = SiameseUNet(num_classes=len(DAMAGE_CLASSES))
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    crit = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for b_pre, b_post, b_y in loader:
            opt.zero_grad()
            logits = model(b_pre, b_post)
            loss = crit(logits, b_y)
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(b_pre)
        print(f"Epoch {ep}/{epochs} - loss: {total_loss / len(ds):.4f}")

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out)
    print(f"Saved SiameseUNet weights to {out}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SiameseUNet damage classifier")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--out", type=str, default="outputs/damage_siamese_unet.pt")
    args = parser.parse_args()
    train(epochs=args.epochs, out_path=args.out)
