"""Account graph, node features, mule labels and time-based snapshots.

Graph: nodes = accounts (bank + account number), directed edges = transactions.

Time split (no leakage of the future into the past):
    train snapshot: graph and features from transactions in [start, t1)
                    labelled nodes = accounts active in [start, t1)
    val snapshot:   graph and features from transactions in [start, t2)
                    labelled nodes = accounts active in [t1, t2)
    test snapshot:  graph and features from all transactions
                    labelled nodes = accounts active in [t2, end)
A node's label is 1 if the account sent or received at least one laundering
transaction inside its window ("touched a laundering tx"). The Is Laundering flag
is never used as a feature.
"""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp

from config import PROC_DIR, SPLIT_QUANTILES, ensure_dirs

EPS = 1e-9
NBR_BASE = ["log_out_cnt", "log_in_cnt", "log_out_sum", "log_in_sum", "log_uniq_out",
            "log_uniq_in", "pass_through", "cross_bank_out_frac", "cross_bank_in_frac"]


def _bc(idx, n, w=None):
    return np.bincount(idx, weights=w, minlength=n).astype("float64")


def _uniq_count(a, b, n, nb):
    """Number of distinct b values per a (e.g. distinct counterparties per account)."""
    key = np.unique(a.astype("int64") * nb + b.astype("int64"))
    return _bc((key // nb).astype("int64"), n)


def node_features(tx, n, formats, with_neighbors=True):
    """Per-account features from the transactions in `tx`. Returns (float32 matrix, names)."""
    src = tx["src"].to_numpy()
    dst = tx["dst"].to_numpy()
    amt = tx["amt_usd"].to_numpy().astype("float64")
    ts = tx["ts"].to_numpy()
    cross = tx["cross_bank"].to_numpy().astype("float64")
    pay_cur = tx["pay_cur"].to_numpy()
    recv_cur = tx["recv_cur"].to_numpy()
    fmt = tx["fmt"].to_numpy()

    f = {}
    out_cnt, in_cnt = _bc(src, n), _bc(dst, n)
    out_sum, in_sum = _bc(src, n, amt), _bc(dst, n, amt)
    out_sq, in_sq = _bc(src, n, amt ** 2), _bc(dst, n, amt ** 2)
    out_max = np.zeros(n); np.maximum.at(out_max, src, amt)
    in_max = np.zeros(n); np.maximum.at(in_max, dst, amt)
    out_mean = out_sum / np.maximum(out_cnt, 1)
    in_mean = in_sum / np.maximum(in_cnt, 1)
    out_std = np.sqrt(np.maximum(out_sq / np.maximum(out_cnt, 1) - out_mean ** 2, 0))
    in_std = np.sqrt(np.maximum(in_sq / np.maximum(in_cnt, 1) - in_mean ** 2, 0))
    uniq_out = _uniq_count(src, dst, n, n)
    uniq_in = _uniq_count(dst, src, n, n)
    self_cnt = _bc(src[src == dst], n)

    f["log_out_cnt"] = np.log1p(out_cnt)
    f["log_in_cnt"] = np.log1p(in_cnt)
    f["log_out_sum"] = np.log1p(out_sum)
    f["log_in_sum"] = np.log1p(in_sum)
    f["log_out_mean"] = np.log1p(out_mean)
    f["log_in_mean"] = np.log1p(in_mean)
    f["log_out_max"] = np.log1p(out_max)
    f["log_in_max"] = np.log1p(in_max)
    f["out_cv"] = out_std / (out_mean + EPS)          # coefficient of variation of amounts
    f["in_cv"] = in_std / (in_mean + EPS)
    f["log_uniq_out"] = np.log1p(uniq_out)            # fan-out
    f["log_uniq_in"] = np.log1p(uniq_in)              # fan-in
    f["out_repeat_ratio"] = out_cnt / np.maximum(uniq_out, 1)
    f["in_repeat_ratio"] = in_cnt / np.maximum(uniq_in, 1)
    f["self_frac"] = self_cnt / np.maximum(out_cnt, 1)
    # money in ~= money out is the classic mule signature
    f["pass_through"] = np.minimum(in_sum, out_sum) / (np.maximum(in_sum, out_sum) + EPS)
    f["net_flow"] = (in_sum - out_sum) / (in_sum + out_sum + EPS)
    f["in_out_cnt_ratio"] = np.log1p(in_cnt) - np.log1p(out_cnt)
    f["cross_bank_out_frac"] = _bc(src, n, cross) / np.maximum(out_cnt, 1)
    f["cross_bank_in_frac"] = _bc(dst, n, cross) / np.maximum(in_cnt, 1)
    f["fx_out_frac"] = _bc(src, n, (pay_cur != recv_cur).astype("float64")) / np.maximum(out_cnt, 1)
    f["n_pay_currencies"] = _uniq_count(src, pay_cur, n, 64)
    f["n_recv_currencies"] = _uniq_count(dst, recv_cur, n, 64)
    for k, name in enumerate(formats):
        col = name.lower().replace(" ", "_")
        m = fmt == k
        f[f"fmt_out_{col}"] = _bc(src[m], n) / np.maximum(out_cnt, 1)
        f[f"fmt_in_{col}"] = _bc(dst[m], n) / np.maximum(in_cnt, 1)

    # timing
    nodes = np.concatenate([src, dst])
    times = np.concatenate([ts, ts])
    first = np.full(n, np.iinfo("int64").max); np.minimum.at(first, nodes, times)
    last = np.zeros(n, dtype="int64"); np.maximum.at(last, nodes, times)
    seen = (out_cnt + in_cnt) > 0
    span_days = np.where(seen, (last - first) / 86400.0, 0.0)
    f["span_days"] = span_days
    f["log_tx_per_day"] = np.log1p((out_cnt + in_cnt) / np.maximum(span_days, 1 / 24))
    hour = (times // 3600) % 24
    f["night_frac"] = _bc(nodes[hour < 6], n) / np.maximum(out_cnt + in_cnt, 1)
    # out-time minus in-time: mules forward soon after receiving
    mean_out_t = _bc(src, n, ts.astype("float64")) / np.maximum(out_cnt, 1)
    mean_in_t = _bc(dst, n, ts.astype("float64")) / np.maximum(in_cnt, 1)
    both = (out_cnt > 0) & (in_cnt > 0)
    f["out_after_in_hours"] = np.where(both, (mean_out_t - mean_in_t) / 3600.0, 0.0)
    f["has_in_and_out"] = both.astype("float64")

    if with_neighbors:
        keep = src != dst
        A = sp.csr_matrix((np.ones(keep.sum(), dtype="float32"), (src[keep], dst[keep])), shape=(n, n))
        A.data[:] = 1.0  # duplicate edges were summed; make it binary
        deg_out = np.asarray(A.sum(1)).ravel()
        deg_in = np.asarray(A.sum(0)).ravel()
        AT = A.T.tocsr()
        for name in NBR_BASE:
            v = f[name]
            f[f"nbr_out_mean_{name}"] = (A @ v) / np.maximum(deg_out, 1)   # over accounts I pay
            f[f"nbr_in_mean_{name}"] = (AT @ v) / np.maximum(deg_in, 1)    # over accounts paying me

    names = list(f)
    X = np.column_stack([f[k] for k in names]).astype("float32")
    return X, names


def unique_edges(tx):
    """Directed (src, dst) pairs with at least one transaction, self loops removed."""
    src = tx["src"].to_numpy().astype("int64")
    dst = tx["dst"].to_numpy().astype("int64")
    keep = src != dst
    key = np.unique(src[keep] << 32 | dst[keep])
    return np.stack([(key >> 32), (key & 0xFFFFFFFF)]).astype("int32")


def snapshot_path(tag, split):
    return PROC_DIR / f"{tag}_{split}.npz"


def build_snapshots(tx, meta, tag, quantiles=SPLIT_QUANTILES):
    ensure_dirs()
    n = meta["n_accounts"]
    ts = tx["ts"].to_numpy()
    t1, t2 = (int(v) for v in np.quantile(ts, quantiles))
    windows = {"train": (0, t1), "val": (t1, t2), "test": (t2, int(ts.max()) + 1)}
    for split, (lo, hi) in windows.items():
        t0 = time.time()
        hist = tx[tx["ts"] < hi]
        win = hist[hist["ts"] >= lo]
        X, names = node_features(hist, n, meta["formats"])
        active = np.zeros(n, bool); active[win["src"]] = True; active[win["dst"]] = True
        y = np.zeros(n, "int8")
        lw = win[win["y"] == 1]
        y[lw["src"]] = 1; y[lw["dst"]] = 1
        prior = hist[hist["ts"] < lo]
        seen_before = np.zeros(n, bool); seen_before[prior["src"]] = True; seen_before[prior["dst"]] = True
        edges = unique_edges(hist)
        np.savez(snapshot_path(tag, split), X=X, names=np.array(names), y=y, mask=active,
                 new_node=active & ~seen_before, edge_index=edges, window=np.array([lo, hi]))
        pos = int(y[active].sum())
        print(f"  {split:5s}: window [{lo/86400:5.1f}d, {hi/86400:5.1f}d)  tx {len(win):>9,}  "
              f"active accounts {active.sum():>8,}  mules {pos:>6,} ({pos / max(active.sum(), 1):.3%})  "
              f"edges {edges.shape[1]:,}  features {X.shape[1]}  [{time.time() - t0:.0f}s]")


def load_snapshot(tag, split):
    d = np.load(snapshot_path(tag, split), allow_pickle=False)
    return {k: d[k] for k in d.files}
