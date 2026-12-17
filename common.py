"""Shared settings, labels and the ECG printout renderer."""
from pathlib import Path
import ast
import random

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "ptb-xl"          # raw PTB-XL files
IMAGES = ROOT / "data" / "images"        # rendered ECG printout images
OUT = ROOT / "outputs"                   # checkpoints, metrics, ONNX model
BASE_URL = "https://physionet.org/files/ptb-xl/1.0.3/"

# NORM/MI/STTC/CD/HYP are PTB-XL's diagnostic superclasses; AFIB covers AFIB and AFLT rhythm codes.
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP", "AFIB"]
CLASS_NAMES = {
    "NORM": "Normal ECG",
    "MI": "Myocardial infarction",
    "STTC": "ST/T change",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
    "AFIB": "Atrial fibrillation or flutter",
}
IMG_H, IMG_W = 384, 736                  # model input size (height, width)
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_labels():
    """Return the PTB-XL table and a multi-hot label matrix, dropping records with no label."""
    db = pd.read_csv(DATA / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    st = pd.read_csv(DATA / "scp_statements.csv", index_col=0)
    diag = st[st["diagnostic"] == 1]

    def to_vec(codes):
        v = np.zeros(len(CLASSES), dtype=np.float32)
        for code in codes:
            if code in diag.index:
                cls = diag.loc[code, "diagnostic_class"]
                if isinstance(cls, str) and cls in CLASSES:
                    v[CLASSES.index(cls)] = 1
            if code in ("AFIB", "AFLT"):
                v[CLASSES.index("AFIB")] = 1
        return v

    Y = np.stack(db["scp_codes"].apply(to_vec).values)
    keep = Y.sum(1) > 0
    return db[keep], Y[keep]


# ---------- renderer: draws a standard 12-lead printout (3x4 + lead II rhythm strip) ----------
PX_MM = 4            # 4 px per mm -> 100 px per second at 25 mm/s, i.e. 1 px per sample at 100 Hz
MV_PX = 10 * PX_MM   # 10 mm per mV
LAYOUT = [["I", "AVR", "V1", "V4"], ["II", "AVL", "V2", "V5"], ["III", "AVF", "V3", "V6"]]
W0, H0 = 1000 + 40, 4 * 30 * PX_MM + 60
PAPERS = [((253, 236, 234), (246, 196, 194), (229, 130, 128)),
          ((255, 244, 240), (240, 200, 200), (220, 120, 125)),
          ((250, 240, 236), (236, 210, 205), (205, 140, 135)),
          ((255, 255, 255), (225, 225, 225), (175, 175, 175))]
_grid_cache = {}


def _grid(i):
    if i not in _grid_cache:
        bg, fine, bold = PAPERS[i]
        im = Image.new("RGB", (W0, H0), bg)
        d = ImageDraw.Draw(im)
        for k, x in enumerate(range(0, W0, PX_MM)):
            d.line([(x, 0), (x, H0)], fill=bold if k % 5 == 0 else fine, width=1)
        for k, y in enumerate(range(0, H0, PX_MM)):
            d.line([(0, y), (W0, y)], fill=bold if k % 5 == 0 else fine, width=1)
        _grid_cache[i] = im
    return _grid_cache[i]


def render_ecg(sig, names, seed=0):
    """sig: (1000, 12) array in mV at 100 Hz. names: lead names. Returns a PIL image (IMG_W x IMG_H)."""
    rng = random.Random(seed)
    idx = {n.upper(): k for k, n in enumerate(names)}
    sig = np.nan_to_num(np.asarray(sig, dtype=np.float32))
    im = _grid(rng.randrange(len(PAPERS))).copy()
    d = ImageDraw.Draw(im)
    ink = rng.choice([(20, 20, 25), (35, 30, 40), (10, 10, 60)])
    width = rng.choice([1, 2, 2, 3])
    x0, top = 20, 30 + 15 * PX_MM
    for r in range(4):
        base = top + r * 30 * PX_MM
        cols = LAYOUT[r] if r < 3 else ["II"]
        seg = 250 if r < 3 else 1000
        for c, lead in enumerate(cols):
            s = sig[c * seg:(c + 1) * seg, idx.get(lead, 0)]
            s = s - np.median(s)
            xs = x0 + c * seg + np.arange(len(s))
            ys = np.clip(base - s * MV_PX, 2, H0 - 3)
            d.line(list(zip(xs.tolist(), ys.tolist())), fill=ink, width=width, joint="curve")
            d.text((x0 + c * seg + 4, base - 13 * PX_MM), lead.replace("AV", "aV"), fill=ink)
            if c:
                d.line([(x0 + c * seg, base - 5 * PX_MM), (x0 + c * seg, base + 5 * PX_MM)], fill=ink, width=2)
    return im.resize((IMG_W, IMG_H), Image.LANCZOS)
