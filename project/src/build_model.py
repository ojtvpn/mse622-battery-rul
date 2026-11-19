"""
Build and persist the final hybrid RF -> LSTM -> XGBoost RUL model.

train_hybrid.py measures the architecture with GroupKFold: every model it fits
is a fold model, scored and discarded. Nothing survives the run, so there is no
artifact to deploy. This script closes that gap. It refits the same pipeline
once on ALL cells of a dataset and writes the result to models/, together with
a loader and a predict() that takes a raw cycle-level dataframe.

The stages, hyperparameters and seed match train_hybrid.py exactly, so the
saved model is the same estimator the paper benchmarks -- only trained on the
full fleet instead of a training fold.

  build(key)            fit on all cells, save artifacts
  load(key)             restore a saved bundle
  predict(bundle, df)   RUL for one cell's cycle-level dataframe

Usage:
  python src/build_model.py                # build hnei and nasa
  python src/build_model.py hnei           # build one
"""
import os, sys, json, glob, time, warnings
import numpy as np
import pandas as pd
import joblib

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

import torch
import torch.nn as nn

from train_hybrid import (
    DATASETS, LSTMEncoder, load_cells, make_windows, train_lstm,
    lstm_predict_embed, SEED, DEVICE,
)

warnings.filterwarnings("ignore")
np.random.seed(SEED); torch.manual_seed(SEED)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
MODELS = os.path.join(ROOT, "models")
os.makedirs(MODELS, exist_ok=True)


def build(key):
    """Refit the full pipeline on every cell of `key` and persist it."""
    cfg = DATASETS[key]
    FEATURES, TARGET = cfg["features"], cfg["target"]
    WINDOW = cfg["window"]
    t0 = time.time()

    cells = load_cells(cfg)
    cell_ids = list(cells.keys())
    RUL_MAX = float(np.concatenate([df[TARGET].values for df in cells.values()]).max())

    # ---- scaler on the whole fleet (no held-out cells at deployment time)
    all_feat = np.concatenate([cells[c][FEATURES].values for c in cell_ids]).astype(np.float32)
    scaler = MinMaxScaler().fit(all_feat)

    S, L, Y = [], [], []
    for c in cell_ids:
        o = make_windows(cells[c], FEATURES, TARGET, scaler, WINDOW)
        if o is None:
            continue
        S.append(o[0]); L.append(o[1]); Y.append(o[2])
    S = np.concatenate(S); L = np.concatenate(L); Y = np.concatenate(Y)
    Y_n = Y / RUL_MAX

    # ---- stage 1: RF feature selection (same 0.5*mean rule as the paper)
    rf_fs = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1).fit(L, Y_n)
    imp = rf_fs.feature_importances_
    keep = np.where(imp >= imp.mean() * 0.5)[0]
    if len(keep) < 2:
        keep = np.argsort(imp)[-4:]
    L_s, S_s = L[:, keep], S[:, :, keep]
    kept_names = [FEATURES[i] for i in keep]

    # ---- stage 2: LSTM temporal encoder
    lstm = train_lstm(S_s, Y_n, n_feat=S_s.shape[2])
    _, emb = lstm_predict_embed(lstm, S_s)

    # ---- stage 3: XGBoost on [selected last-cycle features || LSTM embedding]
    H = np.concatenate([L_s, emb], axis=1)
    xgb_h = xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.04,
                             subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
                             random_state=SEED, n_jobs=-1).fit(H, Y_n)

    pred = xgb_h.predict(H)
    fit = {"MAE": float(mean_absolute_error(Y_n, pred)),
           "RMSE": float(np.sqrt(mean_squared_error(Y_n, pred))),
           "R2": float(r2_score(Y_n, pred)),
           "MAE_cycles": float(mean_absolute_error(Y_n, pred) * RUL_MAX)}

    # ---- persist. torch module saved separately; joblib holds the rest.
    lstm_path = os.path.join(MODELS, f"hybrid_{key}_lstm.pt")
    torch.save({"state_dict": lstm.state_dict(), "n_feat": int(S_s.shape[2])}, lstm_path)

    bundle = {"key": key, "label": cfg["label"], "seed": SEED,
              "features": FEATURES, "kept_idx": keep.tolist(), "kept_features": kept_names,
              "importances": imp.tolist(), "target": TARGET, "window": WINDOW,
              "rul_max": RUL_MAX, "n_cells": len(cell_ids), "cell_ids": cell_ids,
              "n_windows": int(len(Y)), "scaler": scaler, "xgb": xgb_h,
              "lstm_file": os.path.basename(lstm_path), "fit_metrics": fit,
              "build_seconds": round(time.time() - t0, 1)}
    bundle_path = os.path.join(MODELS, f"hybrid_{key}.joblib")
    joblib.dump(bundle, bundle_path)

    card = {k: v for k, v in bundle.items() if k not in ("scaler", "xgb")}
    card["note"] = ("Fitted on all cells. In-sample fit metrics below are NOT "
                    "generalization estimates -- see benchmark_table_%s.csv for "
                    "the cell-disjoint cross-validated result." % key)
    json.dump(card, open(os.path.join(MODELS, f"hybrid_{key}_card.json"), "w"), indent=2)

    print(f"[{cfg['label']}] {len(cell_ids)} cells, {len(Y)} windows, "
          f"{len(FEATURES)} -> {len(keep)} features")
    print(f"  kept: {', '.join(kept_names)}")
    print(f"  in-sample fit: R2 {fit['R2']:.4f}  MAE {fit['MAE']:.4f} "
          f"({fit['MAE_cycles']:.1f} cycles)")
    print(f"  saved: {os.path.relpath(bundle_path, ROOT)} + "
          f"{os.path.relpath(lstm_path, ROOT)}  [{bundle['build_seconds']}s]")
    return bundle


def load(key):
    """Restore a saved bundle, rehydrating the torch encoder."""
    bundle = joblib.load(os.path.join(MODELS, f"hybrid_{key}.joblib"))
    ck = torch.load(os.path.join(MODELS, bundle["lstm_file"]),
                    map_location=DEVICE, weights_only=False)
    lstm = LSTMEncoder(ck["n_feat"]).to(DEVICE)
    lstm.load_state_dict(ck["state_dict"])
    lstm.eval()
    bundle["lstm"] = lstm
    return bundle


def predict(bundle, df):
    """RUL for one cell's cycle-level dataframe.

    Returns (cycle_index, rul_cycles). The first window-1 cycles yield no
    prediction, since the encoder needs a full window of history.
    """
    df = df.sort_values("Cycle_Index").reset_index(drop=True)
    win, keep = bundle["window"], np.array(bundle["kept_idx"])
    X = bundle["scaler"].transform(df[bundle["features"]].values.astype(np.float32))
    seqs = np.array([X[i:i + win] for i in range(len(df) - win + 1)], np.float32)
    if not len(seqs):
        raise ValueError(f"need at least {win} cycles, got {len(df)}")
    lasts = seqs[:, -1, :][:, keep]
    _, emb = lstm_predict_embed(bundle["lstm"], seqs[:, :, keep])
    rul_n = bundle["xgb"].predict(np.concatenate([lasts, emb], axis=1))
    return df["Cycle_Index"].values[win - 1:], rul_n * bundle["rul_max"]


if __name__ == "__main__":
    keys = sys.argv[1:] or list(DATASETS.keys())
    for k in keys:
        print(f"\n########## building {DATASETS[k]['label']} ##########")
        build(k)

    # round-trip check: reload from disk and predict on one real cell
    k = keys[0]
    print(f"\n########## round-trip check ({DATASETS[k]['label']}) ##########")
    b = load(k)
    cfg = DATASETS[k]
    cells = load_cells(cfg)
    cid = list(cells.keys())[0]
    cyc, rul = predict(b, cells[cid])
    true = cells[cid].sort_values("Cycle_Index")[cfg["target"]].values[cfg["window"] - 1:]
    print(f"  cell {cid}: {len(rul)} predictions, "
          f"MAE {mean_absolute_error(true, rul):.1f} cycles")
    print(f"  first: pred {rul[0]:.0f} vs true {true[0]:.0f} | "
          f"last: pred {rul[-1]:.0f} vs true {true[-1]:.0f}")
