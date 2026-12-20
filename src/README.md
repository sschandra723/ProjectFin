# src/ : mule account detection on the IBM AML dataset

| File | What it does |
|---|---|
| `config.py` | Paths (`data/`, `data/processed/`, `outputs/`), split points, seed |
| `data.py` | Reads `data/<dataset>_Trans.csv`, converts amounts to USD, encodes accounts (bank + account number) as integer node ids, caches to `data/processed/` |
| `features.py` | Builds the account graph, ~60 node features, per-account mule labels and the train/val/test time snapshots |
| `prepare_data.py` | Step 1, runs the two above |
| `train_xgb.py` | Step 2, XGBoost baseline + SHAP (global plot and top-3 reasons per flagged account) |
| `train_gnn.py` | Step 3, direction-aware GraphSAGE in PyTorch Geometric |
| `evaluate.py` | PR-AUC, ROC-AUC, precision/recall/F1 at a val-chosen threshold, recall in the top 1% |

## Run (Windows cmd, from the repo root, venv active)

```
cd C:\Users\sscse\Documents\ProjectFin
.venv\Scripts\activate
pip install scikit-learn matplotlib scipy

python src\prepare_data.py --nrows 300000
python src\train_xgb.py --nrows 300000
python src\train_gnn.py --nrows 300000 --epochs 20

python src\prepare_data.py
python src\train_xgb.py
python src\train_gnn.py
```

The `--nrows` lines are a 1-minute smoke test; the last three are the real run.
Results land in `outputs\`. If RAM is tight use `python src\train_gnn.py --hidden 32`.

## Design choices
* Node = `bank_account` string; edge = one transaction (GNN uses unique directed pairs, self-transfers dropped).
* Label = account sent or received at least one `Is Laundering = 1` transaction in its window.
* Time split by transaction count: first 60% train, next 20% val, last 20% test. Each snapshot's
  features use all history up to the window end; only accounts active in the window are scored.
  `test_new_accounts` reports accounts never seen before the test window (the hard, realistic case).
* Threshold is chosen on validation, never on test.
* Imbalance: `scale_pos_weight` (XGBoost) and `pos_weight` (GNN) = negatives / positives.
* Known IBM quirk: laundering continues after normal traffic thins out near the end of the file, so
  the mule rate in the test window can differ a lot from train. Check the printed per-split rates.
