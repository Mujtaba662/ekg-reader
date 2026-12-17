"""Step 1: download PTB-XL 1.0.3 (100 Hz records + label tables, about 200 MB) from PhysioNet."""
import concurrent.futures as cf
import time
import urllib.request

import pandas as pd
from tqdm import tqdm

from common import DATA, BASE_URL


def fetch(rel):
    dst = DATA / rel
    if dst.exists() and dst.stat().st_size > 0:
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    err = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(BASE_URL + rel, timeout=60) as r:
                data = r.read()
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(data)
            tmp.replace(dst)
            return
        except Exception as e:  # network hiccup: wait and retry
            err = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Could not download {rel}: {err}")


def main():
    for f in ["ptbxl_database.csv", "scp_statements.csv"]:
        fetch(f)
    db = pd.read_csv(DATA / "ptbxl_database.csv")
    files = [fn + ext for fn in db["filename_lr"] for ext in (".hea", ".dat")]
    print(f"Downloading {len(files)} files into {DATA}")
    with cf.ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(fetch, files), total=len(files)))
    print("Download complete.")


if __name__ == "__main__":
    main()
