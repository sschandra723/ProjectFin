"""Metrics shared by the XGBoost and GNN scripts."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    i = int(np.argmax(f1[:-1])) if len(thr) else 0
    return float(thr[i]) if len(thr) else 0.5


def metrics(y, p, thr):
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype="float64")
    out = {"n": int(len(y)), "positives": int(y.sum())}
    if y.sum() == 0 or y.sum() == len(y):
        return out
    out["pr_auc"] = float(average_precision_score(y, p))
    out["roc_auc"] = float(roc_auc_score(y, p))
    pred = p >= thr
    tp = int((pred & (y == 1)).sum())
    out["threshold"] = float(thr)
    out["precision"] = tp / max(int(pred.sum()), 1)
    out["recall"] = tp / int(y.sum())
    out["f1"] = 2 * out["precision"] * out["recall"] / max(out["precision"] + out["recall"], 1e-12)
    # analyst view: if we review the top 1% riskiest accounts, how many mules do we catch?
    k = max(1, int(0.01 * len(y)))
    top = np.argsort(-p)[:k]
    out["precision@top1%"] = float(y[top].mean())
    out["recall@top1%"] = float(y[top].sum() / y.sum())
    return out


def report(name, m):
    if "pr_auc" not in m:
        print(f"  {name:22s} n={m['n']:,} positives={m['positives']} (metrics undefined)")
        return
    print(f"  {name:22s} n={m['n']:>8,} pos={m['positives']:>5,}  PR-AUC={m['pr_auc']:.4f}  "
          f"ROC-AUC={m['roc_auc']:.4f}  P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}  "
          f"R@top1%={m['recall@top1%']:.3f}")
