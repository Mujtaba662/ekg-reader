"""Step 3: fine-tune the image model on the rendered printouts (uses your GPU)."""
import argparse
import json
import os
import time

import numpy as np
import torch

torch.backends.cudnn.enabled = False  # AMD Windows workaround (MIOpen batch-norm bug); delete this line on NVIDIA for speed
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from common import CLASSES, IMAGES, IMG_H, IMG_W, MEAN, OUT, STD, load_labels
from model import make_model


def build_tf(train):
    tail = [T.ToTensor(), T.Normalize(MEAN, STD)]
    if not train:
        return T.Compose([T.Resize((IMG_H, IMG_W))] + tail)
    # make clean renders look like phone photos of paper printouts
    return T.Compose([
        T.RandomApply([T.RandomRotation(4, fill=(110, 100, 95))], p=0.6),
        T.RandomPerspective(0.12, p=0.4, fill=(110, 100, 95)),
        T.RandomResizedCrop((IMG_H, IMG_W), scale=(0.85, 1.0),
                            ratio=(IMG_W / IMG_H * 0.92, IMG_W / IMG_H * 1.08)),
        T.ColorJitter(0.35, 0.35, 0.3, 0.03),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.5))], p=0.5),
        T.RandomGrayscale(0.1),
    ] + tail)


class ECGImages(Dataset):
    def __init__(self, ids, Y, train):
        self.ids, self.Y, self.tf = list(ids), Y, build_tf(train)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        im = Image.open(IMAGES / f"{self.ids[i]}.jpg").convert("RGB")
        return self.tf(im), torch.from_numpy(self.Y[i])


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ps, ys = [], []
    for x, y in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            ps.append(torch.sigmoid(model(x.to(device, non_blocking=True)).float()).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def aucs(P, Y):
    out = {}
    for k, c in enumerate(CLASSES):
        out[c] = float(roc_auc_score(Y[:, k], P[:, k])) if 0 < Y[:, k].sum() < len(Y) else float("nan")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0, help="use only this many records (quick test)")
    ap.add_argument("--no-pretrained", action="store_true")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (this will be slow)")
    OUT.mkdir(parents=True, exist_ok=True)

    db, Y = load_labels()
    have = np.array([(IMAGES / f"{i}.jpg").exists() for i in db.index])
    db, Y = db[have], Y[have]
    if a.limit:
        db, Y = db.iloc[: a.limit], Y[: a.limit]
    fold = db["strat_fold"].values
    split = {"train": fold <= 8, "val": fold == 9, "test": fold == 10}   # PTB-XL's recommended split
    for k, m in split.items():
        print(f"{k}: {m.sum()} records")

    def loader(k, train):
        m = split[k]
        return DataLoader(ECGImages(db.index[m], Y[m], train), batch_size=a.bs, shuffle=train,
                          num_workers=a.workers, pin_memory=device.type == "cuda",
                          persistent_workers=a.workers > 0, drop_last=bool(train and m.sum() > a.bs))

    tr, va, te = loader("train", True), loader("val", False), loader("test", False)
    Ytr = Y[split["train"]]
    pos = Ytr.sum(0)
    pos_weight = torch.tensor(np.clip((len(Ytr) - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float32)

    model = make_model(pretrained=not a.no_pretrained).to(device)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * max(1, len(tr)), pct_start=0.15)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in tr:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        P, Yv = predict(model, va, device)
        au = aucs(P, Yv)
        macro = float(np.nanmean(list(au.values())))
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "val_macro_auc": macro, **{f"val_auc_{k}": v for k, v in au.items()}})
        print(f"epoch {ep}/{a.epochs}  loss {tot / max(n, 1):.4f}  val macro AUC {macro:.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in au.items()) + f"  ({time.time() - t0:.0f}s)")
        if macro > best:
            best = macro
            torch.save(model.state_dict(), OUT / "best.pt")
            print("  saved new best model")

    # pick a decision threshold per class on validation (max F1), then score the untouched test fold
    model.load_state_dict(torch.load(OUT / "best.pt", map_location=device))
    Pv, Yv = predict(model, va, device)
    th = {}
    for k, c in enumerate(CLASSES):
        grid = np.linspace(0.05, 0.95, 19)
        th[c] = float(grid[np.argmax([f1_score(Yv[:, k], Pv[:, k] >= g, zero_division=0) for g in grid])])
    Pt, Yt = predict(model, te, device)
    test_auc = aucs(Pt, Yt)
    test_f1 = {c: float(f1_score(Yt[:, k], Pt[:, k] >= th[c], zero_division=0)) for k, c in enumerate(CLASSES)}
    res = {"best_val_macro_auc": best, "test_macro_auc": float(np.nanmean(list(test_auc.values()))),
           "test_auc": test_auc, "test_f1": test_f1, "thresholds": th, "history": hist}
    (OUT / "metrics.json").write_text(json.dumps(res, indent=2))
    print("\nTest results (fold 10, never seen in training):")
    for c in CLASSES:
        print(f"  {c:5s} AUC {test_auc[c]:.3f}  F1 {test_f1[c]:.3f}  threshold {th[c]:.2f}")
    print(f"  macro AUC {res['test_macro_auc']:.3f}\nSaved {OUT / 'best.pt'} and {OUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
