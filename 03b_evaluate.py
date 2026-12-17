"""Step 3b: score the saved best.pt on the test fold and write metrics.json (no training)."""
import importlib
import json

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

torch.backends.cudnn.enabled = False
tr = importlib.import_module("03_train")
from common import CLASSES, IMAGES, OUT, load_labels
from model import make_model

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
db, Y = load_labels()
have = np.array([(IMAGES / f"{i}.jpg").exists() for i in db.index])
db, Y = db[have], Y[have]
fold = db["strat_fold"].values


def loader(m):
    return DataLoader(tr.ECGImages(db.index[m], Y[m], False), batch_size=16, num_workers=0)


model = make_model(pretrained=False).to(device)
model.load_state_dict(torch.load(OUT / "best.pt", map_location=device))

Pv, Yv = tr.predict(model, loader(fold == 9), device)
grid = np.linspace(0.05, 0.95, 19)
th = {c: float(grid[np.argmax([f1_score(Yv[:, k], Pv[:, k] >= g, zero_division=0) for g in grid])])
      for k, c in enumerate(CLASSES)}
Pt, Yt = tr.predict(model, loader(fold == 10), device)
test_auc = tr.aucs(Pt, Yt)
test_f1 = {c: float(f1_score(Yt[:, k], Pt[:, k] >= th[c], zero_division=0)) for k, c in enumerate(CLASSES)}
res = {"best_val_macro_auc": float(np.nanmean(list(tr.aucs(Pv, Yv).values()))),
       "test_macro_auc": float(np.nanmean(list(test_auc.values()))),
       "test_auc": test_auc, "test_f1": test_f1, "thresholds": th}
(OUT / "metrics.json").write_text(json.dumps(res, indent=2))
print("Test results (fold 10, never seen in training):")
for c in CLASSES:
    print(f"  {c:5s} AUC {test_auc[c]:.3f}  F1 {test_f1[c]:.3f}  threshold {th[c]:.2f}")
print(f"  macro AUC {res['test_macro_auc']:.3f}\nSaved {OUT / 'metrics.json'}")
