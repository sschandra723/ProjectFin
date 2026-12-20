r"""Step 3: GraphSAGE (PyTorch Geometric) on the account graph, same time split as XGBoost.

    python src\train_gnn.py
    python src\train_gnn.py --hidden 32 --epochs 100      # lighter on RAM
    python src\train_gnn.py --base-only                    # let the GNN learn neighbour info itself

Model: direction-aware GraphSAGE. Each layer aggregates separately over
  - accounts that pay this account (incoming edges), and
  - accounts this account pays (outgoing edges),
because a mule is defined by money coming in from some accounts and going out to others.

Memory: full-batch training on a sparse CSR adjacency (no per-edge message tensors), so
HI-Small (~500k accounts) needs roughly 2-3 GB RAM with --hidden 64. Uses the GPU if
torch.cuda.is_available().

Writes outputs\gnn_model.pt, outputs\gnn_metrics.json, outputs\gnn_test_scores.csv
"""
import argparse
import json
import pickle
import time
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv

from config import DEFAULT_DATASET, OUT_DIR, PROC_DIR, SEED, ensure_dirs
from evaluate import best_f1_threshold, metrics, report
from features import load_snapshot, snapshot_path
from prepare_data import tag_for

warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")


def csr_adj(rows, cols, n, device):
    """Sparse n x n adjacency in CSR. Row i lists the neighbours node i aggregates from."""
    idx = torch.stack([torch.from_numpy(rows).long(), torch.from_numpy(cols).long()])
    val = torch.ones(idx.shape[1])
    return torch.sparse_coo_tensor(idx, val, (n, n)).coalesce().to_sparse_csr().to(device)


class DirSAGE(nn.Module):
    def __init__(self, in_dim, hidden=64, layers=2, dropout=0.3):
        super().__init__()
        self.inp = nn.Linear(in_dim, hidden)
        self.conv_in = nn.ModuleList([SAGEConv(hidden, hidden, aggr="mean") for _ in range(layers)])
        self.conv_out = nn.ModuleList([SAGEConv(hidden, hidden, aggr="mean") for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 1))
        self.dropout = dropout

    def forward(self, x, adj_in, adj_out):
        h = F.relu(self.inp(x))
        for ci, co, norm in zip(self.conv_in, self.conv_out, self.norms):
            z = ci(h, adj_in) + co(h, adj_out)
            h = h + F.dropout(F.relu(norm(z)), self.dropout, self.training)  # residual
        return self.head(h).squeeze(-1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--patience", type=int, default=30, help="epochs without val PR-AUC gain before stopping")
    p.add_argument("--base-only", action="store_true", help="drop precomputed nbr_* features")
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    ensure_dirs()
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() and not a.cpu else "cpu")
    tag = tag_for(a.dataset, a.nrows)
    if not snapshot_path(tag, "train").exists():
        raise SystemExit(f"No snapshots for {tag}. Run: python src\\prepare_data.py"
                         + (f" --nrows {a.nrows}" if a.nrows else ""))

    snaps = {s: load_snapshot(tag, s) for s in ("train", "val", "test")}
    names = [str(x) for x in snaps["train"]["names"]]
    cols = [i for i, nme in enumerate(names) if not (a.base_only and nme.startswith("nbr_"))]
    n = snaps["train"]["X"].shape[0]

    # standardise with train-window statistics only
    tr = snaps["train"]
    ref = tr["X"][tr["mask"]][:, cols]
    mu, sd = ref.mean(0), ref.std(0) + 1e-6

    def to_graph(s):
        d = snaps[s]
        x = torch.from_numpy(((d["X"][:, cols] - mu) / sd).astype("float32")).to(device)
        src, dst = d["edge_index"]
        return {
            "x": x,
            "adj_in": csr_adj(dst, src, n, device),   # aggregate over senders
            "adj_out": csr_adj(src, dst, n, device),  # aggregate over receivers
            "y": torch.from_numpy(d["y"].astype("float32")).to(device),
            "mask": torch.from_numpy(d["mask"]).to(device),
            "new": d["new_node"],
        }

    t0 = time.time()
    g = {s: to_graph(s) for s in snaps}
    del snaps
    print(f"graphs ready in {time.time() - t0:.0f}s on {device}; {n:,} nodes, {len(cols)} features")

    model = DirSAGE(len(cols), a.hidden, a.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-5)
    ytr = g["train"]["y"][g["train"]["mask"]]
    pos = ytr.sum().clamp(min=1)
    pos_weight = ((len(ytr) - pos) / pos).clamp(max=200)  # mules are ~1% of accounts
    print(f"train mules {int(pos):,} of {len(ytr):,}; pos_weight={pos_weight.item():.0f}")

    @torch.no_grad()
    def predict(s):
        model.eval()
        d = g[s]
        logit = model(d["x"], d["adj_in"], d["adj_out"])
        m = d["mask"]
        return torch.sigmoid(logit[m]).cpu().numpy(), d["y"][m].cpu().numpy(), m.cpu().numpy()

    best, best_state, bad = -1.0, None, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        d = g["train"]
        opt.zero_grad()
        logit = model(d["x"], d["adj_in"], d["adj_out"])
        loss = F.binary_cross_entropy_with_logits(logit[d["mask"]], d["y"][d["mask"]], pos_weight=pos_weight)
        loss.backward()
        opt.step()
        if ep % 5 == 0 or ep == 1:
            pv, yv, _ = predict("val")
            ap = metrics(yv, pv, 0.5).get("pr_auc", 0.0)
            if ap > best:
                best, bad = ap, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 5
            print(f"epoch {ep:4d}  loss {loss.item():.4f}  val PR-AUC {ap:.4f}  best {best:.4f}  "
                  f"[{time.time() - t0:.0f}s]")
            if bad >= a.patience:
                print("early stop")
                break

    model.load_state_dict(best_state)
    p_va, y_va, _ = predict("val")
    p_te, y_te, m_te = predict("test")
    thr = best_f1_threshold(y_va, p_va)
    new_te = g["test"]["new"][m_te]
    res = {
        "val": metrics(y_va, p_va, thr),
        "test": metrics(y_te, p_te, thr),
        "test_new_accounts": metrics(y_te[new_te], p_te[new_te], thr),
    }
    print("Results (threshold picked on val):")
    for k, m in res.items():
        report(k, m)

    torch.save({"state_dict": model.state_dict(), "cols": cols, "mu": mu, "sd": sd,
                "hidden": a.hidden, "layers": a.layers}, OUT_DIR / "gnn_model.pt")
    with open(OUT_DIR / "gnn_metrics.json", "w") as f:
        json.dump({"args": vars(a), **res}, f, indent=2)
    with open(PROC_DIR / f"{tag}_meta.pkl", "rb") as f:
        accounts = pickle.load(f)["accounts"]
    ids = np.flatnonzero(m_te)
    pd.DataFrame({"node_id": ids, "account": accounts[ids], "score": p_te, "is_mule": y_te.astype(int)}) \
        .sort_values("score", ascending=False).to_csv(OUT_DIR / "gnn_test_scores.csv", index=False)
    print(f"Saved model, metrics and scores to {OUT_DIR}")


if __name__ == "__main__":
    main()
