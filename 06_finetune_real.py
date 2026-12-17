"""Step 6: fine-tune the trained model on REAL photographed/scanned EKG printouts.

Starts from outputs/best.pt (the model trained on computer-drawn printouts), then trains on a
mix of real photos (ECG-Image-Database D0) and drawn printouts so it doesn't forget.
Train/val/test use PTB-XL's folds, so no EKG ever shows up in both training and testing.
Saves outputs/best_real.pt and outputs/metrics_real.json.
"""
import argparse
import gc
import importlib
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import transforms as T

torch.backends.cudnn.enabled = False   # AMD Windows workaround (MIOpen batch-norm bug)
tr = importlib.import_module("03_train")
from common import CLASSES, IMAGES, IMG_H, IMG_W, MEAN, OUT, ROOT, STD, load_labels
from model import make_model

REAL = ROOT / "data" / "real"


def real_train_tf():
    # real photos already have real-world mess; add only mild extra variation
    return T.Compose([
        T.Resize((IMG_H, IMG_W)),
        T.RandomApply([T.RandomRotation(3, fill=(110, 100, 95))], p=0.4),
        T.RandomResizedCrop((IMG_H, IMG_W), scale=(0.9, 1.0),
                            ratio=(IMG_W / IMG_H * 0.95, IMG_W / IMG_H * 1.05)),
        T.ColorJitter(0.25, 0.25, 0.2, 0.02),
        T.RandomApply([T.GaussianBlur(5, (0.1, 1.2))], p=0.3),
        T.RandomGrayscale(0.1),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


class Files(Dataset):
    def __init__(self, paths, Y, tf):
        self.paths, self.Y, self.tf = list(paths), Y, tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB")), torch.from_numpy(self.Y[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    ap.add_argument("--synth-ratio", type=float, default=1.0,
                    help="drawn printouts per real photo in each epoch (keeps old skills)")
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU (this will be slow)")

    db, Y = load_labels()
    lab = dict(zip(db.index, Y))
    fold = db["strat_fold"]

    idx = pd.read_csv(REAL / "index.csv")
    idx = idx[idx["ecg_id"].isin(lab.keys())]
    sp = idx["ecg_id"].map(fold)
    real = {k: idx[m] for k, m in {"train": sp <= 8, "val": sp == 9, "test": sp == 10}.items()}
    for k, d in real.items():
        print(f"real {k}: {len(d)} images from {d['ecg_id'].nunique()} EKGs")

    def real_ds(k, tf):
        d = real[k]
        return Files([REAL / f for f in d["file"]], np.stack([lab[e] for e in d["ecg_id"]]), tf)

    have = np.array([(IMAGES / f"{i}.jpg").exists() for i in db.index])
    sdb, sY = db[have], Y[have]
    sm = sdb["strat_fold"].values
    synth_train = Files([IMAGES / f"{i}.jpg" for i in sdb.index[sm <= 8]], sY[sm <= 8], tr.build_tf(True))
    synth_test = Files([IMAGES / f"{i}.jpg" for i in sdb.index[sm == 10]], sY[sm == 10], tr.build_tf(False))

    real_train = real_ds("train", real_train_tf())
    real_val = real_ds("val", tr.build_tf(False))
    real_test = real_ds("test", tr.build_tf(False))

    def eval_loader(ds):
        return DataLoader(ds, batch_size=16, num_workers=2)

    model = make_model(pretrained=False).to(device)
    model.load_state_dict(torch.load(OUT / "best.pt", map_location=device))

    P, Yv = tr.predict(model, eval_loader(real_val), device)
    base_val = tr.aucs(P, Yv)
    P, Yt = tr.predict(model, eval_loader(real_test), device)
    base_test = tr.aucs(P, Yt)
    print(f"BEFORE fine-tuning, real-photo AUC: val {np.nanmean(list(base_val.values())):.3f}  "
          f"test {np.nanmean(list(base_test.values())):.3f}")

    Ytr = np.concatenate([real_train.Y, synth_train.Y])
    pos = Ytr.sum(0)
    pos_weight = torch.tensor(np.clip((len(Ytr) - pos) / np.maximum(pos, 1), 1, 10), dtype=torch.float32)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    n_synth = min(len(synth_train), int(len(real_train) * a.synth_ratio))
    steps = a.epochs * ((len(real_train) + n_synth) // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps + a.epochs, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(0.998), use_buffers=True)

    rng = np.random.default_rng(0)
    best, hist = -1.0, []
    for ep in range(1, a.epochs + 1):
        pick = rng.choice(len(synth_train), n_synth, replace=False)
        loader = DataLoader(ConcatDataset([real_train, Subset(synth_train, pick)]), batch_size=a.bs,
                            shuffle=True, drop_last=True, num_workers=a.workers,
                            pin_memory=device.type == "cuda")
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = lossf(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            ema.update_parameters(model)
            tot += loss.item() * len(x)
            n += len(x)
        del loader
        P, Yv = tr.predict(ema.module, eval_loader(real_val), device)
        au = tr.aucs(P, Yv)
        macro = float(np.nanmean(list(au.values())))
        hist.append({"epoch": ep, "train_loss": tot / max(n, 1), "real_val_macro_auc": macro})
        print(f"epoch {ep}/{a.epochs}  loss {tot / max(n, 1):.4f}  REAL-photo val AUC {macro:.3f}  "
              + "  ".join(f"{k} {v:.3f}" for k, v in au.items()) + f"  ({time.time() - t0:.0f}s)")
        if ep == 1 or macro > best:
            best = macro
            torch.save(ema.module.state_dict(), OUT / "best_real.pt")
            print("  saved new best model")

    gc.collect()
    model.load_state_dict(torch.load(OUT / "best_real.pt", map_location=device))
    Pv, Yv = tr.predict(model, eval_loader(real_val), device)
    grid = np.linspace(0.05, 0.95, 19)
    th = {c: float(grid[np.argmax([f1_score(Yv[:, k], Pv[:, k] >= g, zero_division=0) for g in grid])])
          for k, c in enumerate(CLASSES)}
    Pt, Yt = tr.predict(model, eval_loader(real_test), device)
    test_auc = tr.aucs(Pt, Yt)
    test_f1 = {c: float(f1_score(Yt[:, k], Pt[:, k] >= th[c], zero_division=0)) for k, c in enumerate(CLASSES)}
    Ps, Ys = tr.predict(model, eval_loader(synth_test), device)
    synth_auc = tr.aucs(Ps, Ys)
    res = {"best_real_val_macro_auc": best,
           "real_test_macro_auc_before": float(np.nanmean(list(base_test.values()))),
           "test_macro_auc": float(np.nanmean(list(test_auc.values()))),
           "test_auc": test_auc, "test_f1": test_f1, "thresholds": th,
           "drawn_test_macro_auc": float(np.nanmean(list(synth_auc.values()))), "history": hist}
    (OUT / "metrics_real.json").write_text(json.dumps(res, indent=2))
    print("\nREAL-photo test results (EKGs never seen in training):")
    for c in CLASSES:
        print(f"  {c:5s} AUC {base_test[c]:.3f} -> {test_auc[c]:.3f}  F1 {test_f1[c]:.3f}  threshold {th[c]:.2f}")
    print(f"  macro AUC {res['real_test_macro_auc_before']:.3f} -> {res['test_macro_auc']:.3f}")
    print(f"  computer-drawn test AUC is now {res['drawn_test_macro_auc']:.3f} (was 0.937)")
    print(f"Saved {OUT / 'best_real.pt'} and {OUT / 'metrics_real.json'}")


if __name__ == "__main__":
    main()
