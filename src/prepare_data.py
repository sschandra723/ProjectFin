r"""Step 1: load the csv, build the account graph, features, labels and time-split snapshots.

    python src\prepare_data.py                       # HI-Small, full file
    python src\prepare_data.py --nrows 500000        # quick smoke test on the first 500k rows
    python src\prepare_data.py --dataset LI-Small    # another IBM AML file
"""
import argparse
import time

from config import DEFAULT_DATASET
from data import load_transactions
from features import build_snapshots


def tag_for(dataset, nrows):
    return dataset if nrows is None else f"{dataset}_n{nrows}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--nrows", type=int, default=None, help="read only the first N rows (for testing)")
    p.add_argument("--force", action="store_true", help="re-read the csv even if a cache exists")
    a = p.parse_args()

    t0 = time.time()
    tx, meta = load_transactions(a.dataset, a.nrows, a.force)
    print(f"{len(tx):,} transactions, {meta['n_accounts']:,} accounts, "
          f"{int(tx['y'].sum()):,} laundering tx")
    print("Building time-split snapshots ...")
    build_snapshots(tx, meta, tag_for(a.dataset, a.nrows))
    print(f"Done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
