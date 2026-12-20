"""Load an IBM AML *_Trans.csv into a compact, integer-encoded DataFrame.

Output columns (one row per transaction, sorted by time):
    ts          int32   seconds since the first transaction
    src, dst    int32   account ids (node ids); an account is (bank, account number)
    amt_usd     float32 amount paid, converted to US dollars
    pay_cur     int8    payment currency code
    recv_cur    int8    receiving currency code
    fmt         int8    payment format code (see meta["formats"])
    cross_bank  bool    sender bank != receiver bank
    y           int8    Is Laundering

The first load of HI-Small takes 1-2 minutes and ~2 GB RAM at peak; afterwards the
cached pickle in data/processed/ loads in seconds and uses ~150 MB.
"""
import pickle
import time

import numpy as np
import pandas as pd

from config import DATA_DIR, PROC_DIR, ensure_dirs

RAW_DTYPES = {
    "Timestamp": "string",
    "From Bank": "string",
    "Account": "string",
    "To Bank": "string",
    "Account.1": "string",
    "Amount Received": "float64",
    "Receiving Currency": "category",
    "Amount Paid": "float64",
    "Payment Currency": "category",
    "Payment Format": "category",
    "Is Laundering": "int8",
}


def _cache_paths(dataset, nrows):
    tag = dataset if nrows is None else f"{dataset}_n{nrows}"
    return PROC_DIR / f"{tag}_tx.pkl", PROC_DIR / f"{tag}_meta.pkl"


def _usd_rates(df):
    """Exchange rate to USD per currency, learned from the data itself.

    The IBM generator uses fixed rates, so the median of paid/received on rows that
    pay in currency C and receive in US Dollar recovers the rate for C.
    """
    rates = {"US Dollar": 1.0}
    pay = df["Payment Currency"].astype(str)
    recv = df["Receiving Currency"].astype(str)
    for cur in pay.unique():
        if cur in rates:
            continue
        m = (pay == cur) & (recv == "US Dollar") & (df["Amount Paid"] > 0)
        if m.sum() < 5:  # fall back to the reverse direction
            m2 = (pay == "US Dollar") & (recv == cur) & (df["Amount Received"] > 0)
            if m2.sum() >= 5:
                rates[cur] = float(np.median(df.loc[m2, "Amount Paid"] / df.loc[m2, "Amount Received"]))
                continue
            rates[cur] = 1.0
            print(f"  warning: no USD pairs for {cur}; using rate 1.0")
            continue
        rates[cur] = float(np.median(df.loc[m, "Amount Received"] / df.loc[m, "Amount Paid"]))
    return rates


def load_transactions(dataset="HI-Small", nrows=None, force=False):
    """Return (tx DataFrame, meta dict). Uses the cache when present."""
    ensure_dirs()
    tx_path, meta_path = _cache_paths(dataset, nrows)
    if tx_path.exists() and meta_path.exists() and not force:
        tx = pd.read_pickle(tx_path)
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        return tx, meta

    csv = DATA_DIR / f"{dataset}_Trans.csv"
    if not csv.exists():
        raise FileNotFoundError(f"{csv} not found. Put the IBM AML csv files in {DATA_DIR}")
    t0 = time.time()
    print(f"Reading {csv} ...")
    raw = pd.read_csv(csv, dtype=RAW_DTYPES, nrows=nrows)
    print(f"  {len(raw):,} rows in {time.time() - t0:.0f}s")

    # Timestamps look like "2022/09/01 00:20"
    ts = pd.to_datetime(raw["Timestamp"], format="%Y/%m/%d %H:%M")
    start = ts.min()
    ts_sec = ((ts - start).dt.total_seconds()).astype("int32")

    # Node key = bank + account number (the same account number can exist in two banks)
    src_key = raw["From Bank"].str.cat(raw["Account"], sep="_")
    dst_key = raw["To Bank"].str.cat(raw["Account.1"], sep="_")
    codes, accounts = pd.factorize(pd.concat([src_key, dst_key], ignore_index=True))
    n = len(raw)
    src = codes[:n].astype("int32")
    dst = codes[n:].astype("int32")
    del src_key, dst_key, codes

    rates = _usd_rates(raw)
    pay_rate = raw["Payment Currency"].astype(str).map(rates).astype("float64")
    amt_usd = (raw["Amount Paid"] * pay_rate).astype("float32")

    currencies = sorted(set(raw["Payment Currency"].cat.categories) | set(raw["Receiving Currency"].cat.categories))
    cur_index = {c: i for i, c in enumerate(currencies)}
    formats = sorted(raw["Payment Format"].cat.categories)
    fmt_index = {c: i for i, c in enumerate(formats)}

    tx = pd.DataFrame({
        "ts": ts_sec,
        "src": src,
        "dst": dst,
        "amt_usd": amt_usd,
        "pay_cur": raw["Payment Currency"].astype(str).map(cur_index).astype("int8"),
        "recv_cur": raw["Receiving Currency"].astype(str).map(cur_index).astype("int8"),
        "fmt": raw["Payment Format"].astype(str).map(fmt_index).astype("int8"),
        "cross_bank": (raw["From Bank"] != raw["To Bank"]).to_numpy(),
        "y": raw["Is Laundering"].to_numpy(),
    })
    del raw
    tx = tx.sort_values("ts", kind="stable").reset_index(drop=True)

    meta = {
        "dataset": dataset,
        "start_time": str(start),
        "n_accounts": len(accounts),
        "accounts": np.asarray(accounts, dtype=object),  # node id -> "bank_account"
        "currencies": currencies,
        "formats": formats,
        "usd_rates": rates,
    }
    tx.to_pickle(tx_path)
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"  {meta['n_accounts']:,} accounts, {int(tx.y.sum()):,} laundering tx; cached to {tx_path} "
          f"({time.time() - t0:.0f}s)")
    return tx, meta
