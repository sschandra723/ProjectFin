r"""Step 2: XGBoost baseline on node features, with SHAP explanations.

    python src\train_xgb.py
    python src\train_xgb.py --nrows 500000     # if you prepared a smoke-test sample

Writes to outputs\:
    xgb_model.json             trained model
    xgb_metrics.json           val/test metrics
    xgb_test_scores.csv        risk score for every test-window account
    xgb_top_accounts.csv       top 200 riskiest accounts with their top-3 SHAP reasons
    shap_importance.csv        mean |SHAP| per feature
    shap_summary.png           SHAP beeswarm plot (for the deck)
"""
import argparse
import json
import pickle

import numpy as np
import pandas as pd
import xgboost as xgb

from config import DEFAULT_DATASET, OUT_DIR, PROC_DIR, SEED, ensure_dirs
from evaluate import best_f1_threshold, metrics, report
from features import load_snapshot, snapshot_path
from prepare_data import tag_for


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default=DEFAULT_DATASET)
    p.add_argument("--nrows", type=int, default=None)
    p.add_argument("--no-neighbors", action="store_true", help="drop the 1-hop neighbour aggregate features")
    p.add_argument("--shap-sample", type=int, default=5000)
    a = p.parse_args()
    ensure_dirs()
    tag = tag_for(a.dataset, a.nrows)
    if not snapshot_path(tag, "train").exists():
        raise SystemExit(f"No snapshots for {tag}. Run: python src\\prepare_data.py"
                         + (f" --nrows {a.nrows}" if a.nrows else ""))

    snaps = {s: load_snapshot(tag, s) for s in ("train", "val", "test")}
    names = [str(x) for x in snaps["train"]["names"]]
    cols = [i for i, nme in enumerate(names) if not (a.no_neighbors and nme.startswith("nbr_"))]
    names = [names[i] for i in cols]

    def xy(s):
        d = snaps[s]
        m = d["mask"]
        return d["X"][m][:, cols], d["y"][m], np.flatnonzero(m), d["new_node"][m]

    Xtr, ytr, _, _ = xy("train")
    Xva, yva, _, _ = xy("val")
    Xte, yte, ids_te, new_te = xy("test")
    pos = max(int(ytr.sum()), 1)
    spw = (len(ytr) - pos) / pos
    print(f"train {len(ytr):,} accounts ({pos:,} mules), val {len(yva):,} ({int(yva.sum()):,}), "
          f"test {len(yte):,} ({int(yte.sum()):,}); {len(names)} features; scale_pos_weight={spw:.0f}")

    model = xgb.XGBClassifier(
        n_estimators=1000, learning_rate=0.05, max_depth=6, min_child_weight=5,
        subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
        tree_method="hist", eval_metric="aucpr", early_stopping_rounds=50,
        n_jobs=-1, random_state=SEED,
    )
    model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=100)
    print(f"best iteration: {model.best_iteration}")

    p_va = model.predict_proba(Xva)[:, 1]
    p_te = model.predict_proba(Xte)[:, 1]
    thr = best_f1_threshold(yva, p_va)  # threshold chosen on validation only
    res = {
        "val": metrics(yva, p_va, thr),
        "test": metrics(yte, p_te, thr),
        "test_new_accounts": metrics(yte[new_te], p_te[new_te], thr),
    }
    print("Results (threshold picked on val):")
    for k, m in res.items():
        report(k, m)

    model.save_model(OUT_DIR / "xgb_model.json")
    with open(OUT_DIR / "xgb_metrics.json", "w") as f:
        json.dump({"features": names, **res}, f, indent=2)

    with open(PROC_DIR / f"{tag}_meta.pkl", "rb") as f:
        accounts = pickle.load(f)["accounts"]
    scores = pd.DataFrame({"node_id": ids_te, "account": accounts[ids_te], "score": p_te, "is_mule": yte})
    scores.sort_values("score", ascending=False).to_csv(OUT_DIR / "xgb_test_scores.csv", index=False)

    # ---- SHAP: exact TreeSHAP via xgboost (pred_contribs), plotted with the shap package
    rng = np.random.default_rng(SEED)
    pos_idx = np.flatnonzero(yte == 1)
    neg_idx = np.flatnonzero(yte == 0)
    n_pos = min(len(pos_idx), a.shap_sample // 4)
    n_neg = min(len(neg_idx), a.shap_sample - n_pos)
    sample = np.concatenate([rng.choice(pos_idx, n_pos, replace=False), rng.choice(neg_idx, n_neg, replace=False)])
    booster = model.get_booster()
    contrib = booster.predict(xgb.DMatrix(Xte[sample], feature_names=names), pred_contribs=True,
                              iteration_range=(0, model.best_iteration + 1))
    shap_vals = contrib[:, :-1]  # last column is the bias
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(shap_vals).mean(0)})
    imp.sort_values("mean_abs_shap", ascending=False).to_csv(OUT_DIR / "shap_importance.csv", index=False)
    print("Top 10 features by mean |SHAP|:")
    print(imp.sort_values("mean_abs_shap", ascending=False).head(10).to_string(index=False))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import shap
        shap.summary_plot(shap_vals, Xte[sample], feature_names=names, max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(OUT_DIR / "shap_summary.png", dpi=150)
        plt.close()
    except Exception as e:  # plotting is optional
        print(f"  (skipped SHAP plot: {e})")

    # per-account reasons for the riskiest accounts (what the analyst dashboard/API will show)
    top = np.argsort(-p_te)[:200]
    c_top = booster.predict(xgb.DMatrix(Xte[top], feature_names=names), pred_contribs=True,
                            iteration_range=(0, model.best_iteration + 1))[:, :-1]
    rows = []
    for r, i in enumerate(top):
        order = np.argsort(-c_top[r])[:3]
        rows.append({
            "account": accounts[ids_te[i]], "score": float(p_te[i]), "is_mule": int(yte[i]),
            **{f"reason_{j + 1}": f"{names[k]}={Xte[i, k]:.3g} (+{c_top[r, k]:.2f})" for j, k in enumerate(order)},
        })
    pd.DataFrame(rows).to_csv(OUT_DIR / "xgb_top_accounts.csv", index=False)
    print(f"Saved model, metrics, scores and SHAP outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
