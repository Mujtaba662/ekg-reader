"""Step 2: turn every PTB-XL record into a realistic 12-lead printout image (JPEG)."""
import argparse
from multiprocessing import Pool, cpu_count

import wfdb
from tqdm import tqdm

from common import DATA, IMAGES, load_labels, render_ecg


def work(item):
    ecg_id, fn = item
    out = IMAGES / f"{ecg_id}.jpg"
    if out.exists():
        return
    sig, fields = wfdb.rdsamp(str(DATA / fn))
    render_ecg(sig, fields["sig_name"], seed=int(ecg_id)).save(out, quality=90)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only render this many (for a quick test)")
    ap.add_argument("--workers", type=int, default=max(1, cpu_count() - 1))
    a = ap.parse_args()
    IMAGES.mkdir(parents=True, exist_ok=True)
    db, _ = load_labels()
    items = list(zip(db.index, db["filename_lr"]))
    if a.limit:
        items = items[: a.limit]
    print(f"Rendering {len(items)} ECG images into {IMAGES} with {a.workers} workers")
    with Pool(a.workers) as p:
        list(tqdm(p.imap_unordered(work, items, chunksize=16), total=len(items)))
    print("Rendering complete.")


if __name__ == "__main__":
    main()
