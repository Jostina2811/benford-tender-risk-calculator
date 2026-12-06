"""Fit the reference baseline offline and save it to models/.

Usage:  python scripts/fit_baseline.py --raw dataset_1.csv dataset_2.csv
        python scripts/fit_baseline.py            # re-fits from data/reference_clean.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tenderrisk.model import Baseline          # noqa: E402
from tenderrisk.preprocess import clean_reference   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", nargs="*", help="raw OCDS tender CSV files (combined and cleaned)")
    ap.add_argument("--out", default=str(ROOT / "models"))
    a = ap.parse_args()
    if a.raw:
        raw = pd.concat([pd.read_csv(f, low_memory=False, dtype=str) for f in a.raw], ignore_index=True)
        ref, log = clean_reference(raw)
        ref.to_csv(ROOT / "data" / "reference_clean.csv", index=False)
    else:
        ref = pd.read_csv(ROOT / "data" / "reference_clean.csv")
        log = {"final_rows": len(ref)}
    print("cleaning:", log)
    base = Baseline.fit(ref, cleaning_log=log)
    base.save(a.out)
    m = base.st["meta"]
    print(f"reference rows {m['n_reference']}, clusters {m['n_clusters']}, noise {m['n_noise']}, "
          f"AE iters {m['ae_iterations']}, AE loss {m['ae_final_loss']:.4f}")
    print("saved to", a.out)


if __name__ == "__main__":
    main()
