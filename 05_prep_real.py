"""Step 5: prepare the real photographed/scanned EKGs (ECG-Image-Database, PTB-XL subset "D0").

Put the unzipped D0 folder anywhere under data/ecg-image-database, then run:
    python 05_prep_real.py
It matches every D0 record to its PTB-XL record (and double-checks the match by comparing
the actual heartbeat signals), shrinks the big photos so training is fast, and writes
data/real/index.csv.
"""
import argparse
import re
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from PIL import Image, ImageOps
from scipy.signal import resample_poly

from common import DATA, ROOT, load_labels

Image.MAX_IMAGE_PIXELS = None
REAL = ROOT / "data" / "real"
IMG_EXT = {".jpg", ".jpeg", ".png"}
MAX_W = 1472  # 2x the model's input width; plenty of detail, much smaller files


warnings.filterwarnings("ignore", category=DeprecationWarning)
read = wfdb.rdrecord


def lead_ii(rec):
    names = [n.upper() for n in rec.sig_name]
    k = names.index("II") if "II" in names else 1
    x = rec.p_signal[:, k].astype(float)
    if rec.fs != 100:
        x = np.where(np.isnan(x), 0, x)
        x = resample_poly(x, 100, int(rec.fs))
    return x


def check_record(job):
    """Return (hea_path, ecg_id, correlation with the PTB-XL record) for one D0 record."""
    hea, ecg_id, ptb_file = job
    try:
        a = lead_ii(read(str(hea.with_suffix(""))))
        b = lead_ii(read(str(DATA / ptb_file)))
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
        ok = ~(np.isnan(a) | np.isnan(b)) & (a != 0)
        if ok.sum() < 200:
            return hea, ecg_id, float("nan")
        return hea, ecg_id, float(np.corrcoef(a[ok], b[ok])[0, 1])
    except Exception as e:
        return hea, ecg_id, f"{type(e).__name__}: {e}"


def shrink(job):
    src, dst = job
    if dst.exists():
        return True
    try:
        im = Image.open(src)
        im.draft("RGB", (MAX_W, MAX_W))      # fast JPEG downscale while decoding
        im = ImageOps.exif_transpose(im).convert("RGB")
        if im.width > MAX_W:
            im = im.resize((MAX_W, round(im.height * MAX_W / im.width)), Image.LANCZOS)
        im.save(dst, quality=90)
        return True
    except Exception as e:
        print("skip", src.name, e)
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=str(ROOT / "data" / "ecg-image-database"))
    ap.add_argument("--min-corr", type=float, default=0.8)
    a = ap.parse_args()

    db, _ = load_labels()
    heas = sorted(Path(a.src).rglob("*.hea"))
    print(f"found {len(heas)} record headers under {a.src}")
    jobs = []
    for h in heas:
        m = re.match(r"^(?:D0_)?0*(\d+)", h.stem)
        if m and int(m.group(1)) in db.index:
            eid = int(m.group(1))
            jobs.append((h, eid, db.loc[eid, "filename_lr"]))
    print(f"{len(jobs)} of them have a PTB-XL id with a label")
    if not jobs:
        raise SystemExit("No D0 records found. Check that the D0 folder is inside --src, then send Claude a screenshot.")

    with Pool() as pool:
        checks = pool.map(check_record, jobs, chunksize=8)
    errs = [c for _, _, c in checks if isinstance(c, str)]
    if errs:
        print(f"{len(errs)} records could not be read, first error: {errs[0]}")
    checks = [(h, e, float("nan") if isinstance(c, str) else c) for h, e, c in checks]
    corr = np.array([c for _, _, c in checks])
    good = [(h, e) for h, e, c in checks if c >= a.min_corr]
    print(f"signal check: {len(good)}/{len(checks)} records match PTB-XL (median correlation {np.nanmedian(corr):.3f})")
    if len(good) < 0.5 * len(checks):
        raise SystemExit("Most records did not match PTB-XL. Send Claude this output and one .hea file.")

    REAL.mkdir(parents=True, exist_ok=True)
    rows, work = [], []
    for h, eid in good:
        imgs = sorted(p for p in h.parent.iterdir() if p.suffix.lower() in IMG_EXT)
        for k, p in enumerate(imgs):
            dst = REAL / f"{eid:05d}_{k:02d}.jpg"
            work.append((p, dst))
            rows.append({"file": dst.name, "ecg_id": eid, "source": p.name,
                         "fold": int(db.loc[eid, "strat_fold"])})
    print(f"shrinking {len(work)} images ...")
    with Pool() as pool:
        ok = pool.map(shrink, work, chunksize=4)
    idx = pd.DataFrame([r for r, o in zip(rows, ok) if o])
    idx.to_csv(REAL / "index.csv", index=False)
    by = idx.groupby(idx["fold"].map(lambda f: "train" if f <= 8 else "val" if f == 9 else "test"))
    print("images per split:", by.size().to_dict(), "| records:", by["ecg_id"].nunique().to_dict())
    print("Saved", REAL / "index.csv")


if __name__ == "__main__":
    main()
