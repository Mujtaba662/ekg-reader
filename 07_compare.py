"""Step 7: compare ways of combining models on REAL photos (no training, a few minutes).

  real      = photo-tuned model alone (best_real.pt)
  average   = average of the original model (best.pt) and the photo-tuned one
  real+TTA  = photo-tuned model, each image scored 4 times with small zoom/shift, averaged
"""
import importlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

torch.backends.cudnn.enabled = False
tr = importlib.import_module("03_train")
ft = importlib.import_module("06_finetune_real")
from common import CLASSES, IMG_H, IMG_W, OUT, load_labels
from model import make_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
db, Y = load_labels()
lab = dict(zip(db.index, Y))
idx = pd.read_csv(ft.REAL / "index.csv")
idx = idx[idx["ecg_id"].isin(lab.keys())]
sp = idx["ecg_id"].map(db["strat_fold"])


def ds(mask):
    d = idx[mask]
    return ft.Files([ft.REAL / f for f in d["file"]], np.stack([lab[e] for e in d["ecg_id"]]), tr.build_tf(False))


def load(name):
    m = make_model(pretrained=False).to(device)
    m.load_state_dict(torch.load(OUT / name, map_location=device))
    return m.eval()


def views(x):
    """original + 3 slight zoom/shift variants, all back at model size"""
    out = [x]
    for s, dx, dy in [(0.94, 0, 0), (0.94, 0.03, 0.02), (0.94, -0.03, -0.02)]:
        h, w = int(IMG_H * s), int(IMG_W * s)
        y0 = int((IMG_H - h) / 2 + dy * IMG_H)
        x0 = int((IMG_W - w) / 2 + dx * IMG_W)
        out.append(F.interpolate(x[:, :, y0:y0 + h, x0:x0 + w], size=(IMG_H, IMG_W), mode="bilinear", align_corners=False))
    return out


@torch.no_grad()
def scores(models, data, tta=False):
    ps, ys = [], []
    for x, y in DataLoader(data, batch_size=16, num_workers=2):
        x = x.to(device)
        acc = []
        for m in models:
            for v in (views(x) if tta else [x]):
                with torch.autocast(device.type, enabled=device.type == "cuda"):
                    acc.append(torch.sigmoid(m(v).float()))
        ps.append(torch.stack(acc).mean(0).cpu())
        ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def main():
    base, real = load("best.pt"), load("best_real.pt")
    rows = []
    for split, mask in [("val", sp == 9), ("test", sp == 10)]:
        data = ds(mask)
        for name, models, tta in [("real", [real], False), ("average", [base, real], False), ("real+TTA", [real], True)]:
            au = tr.aucs(*scores(models, data, tta))
            rows.append({"split": split, "method": name, "macro": np.nanmean(list(au.values())), **au})
            print(f"{split:4s} {name:9s} macro AUC {rows[-1]['macro']:.3f}  "
                  + "  ".join(f"{c} {au[c]:.3f}" for c in CLASSES), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "compare.csv", index=False)
    print("Saved", OUT / "compare.csv")


if __name__ == "__main__":
    main()
