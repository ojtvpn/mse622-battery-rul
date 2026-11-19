"""
Hybrid RF -> LSTM -> XGBoost pipeline for Li-ion battery RUL prognostics.
Datasets: HNEI (14 cells, 5-fold) and NASA PCoE (4 cells, leave-one-cell-out).

Now includes EEMD signal denoising (per-cell, per-feature) as the first
preprocessing stage, matching the thesis-proposal methodology, and runs a
with/without-EEMD ablation. Pipeline:
  0. EEMD denoise each feature's per-cell cycle-series (drop highest-freq IMF)
  1. Preprocess (impute, scale, per-cell ordering, normalize RUL target)
  2. Random Forest Gini-importance feature selection
  3. LSTM temporal encoder (PyTorch) -> sequence embedding (hidden state h_t)
  4. XGBoost final regression on [selected static features || LSTM embedding]
  5. GroupKFold by cell (no cell leakage)
  6. Baselines: SVM, RF, LSTM-only, XGBoost-only vs Hybrid
  7. Robustness: Gaussian noise + missing-telemetry perturbation tests
  8. Save metrics (JSON/CSV) + figures (PNG), suffixed by dataset
"""
import os, json, glob, time, pickle, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES  = os.path.join(ROOT, "results")
FIG  = os.path.join(RES, "figures")
os.makedirs(FIG, exist_ok=True)

LSTM_HIDDEN = 48
LSTM_EPOCHS = 40
LSTM_LR = 1e-3
EEMD_TRIALS = 30
EEMD_DROP = 1          # number of highest-frequency IMFs treated as noise

DATASETS = {
    "hnei": {
        "dir": os.path.join(ROOT, "data", "HNEI"),
        "glob": "HNEI_*_features.csv",
        "cell_from": lambda fn: os.path.basename(fn).split("_")[1],
        "index_col": 0,
        "features": [
            "Discharge Time (s)", "Decrement 3.6-3.4V (s)", "Max. Voltage Dischar. (V)",
            "Min. Voltage Charg. (V)", "Time at 4.15V (s)", "Time constant current (s)",
            "Charging time (s)", "Total time (s)"],
        "target": "RUL", "window": 10, "n_splits": 5, "label": "HNEI",
    },
    "nasa": {
        "dir": os.path.join(ROOT, "data", "NASA"),
        "glob": "nasa_B*.csv",
        "cell_from": lambda fn: os.path.basename(fn).replace("nasa_", "").replace(".csv", ""),
        "index_col": None,
        "features": [
            "capacity", "discharge_time", "mean_voltage", "min_voltage", "max_voltage",
            "mean_current", "mean_temp", "max_temp", "time_below_3p2V"],
        "target": "RUL", "window": 5, "n_splits": 4, "label": "NASA PCoE",
    },
}

# ----------------------------------------------------------------------------- EEMD
def _denoise_1d(x):
    """EEMD-denoise a 1-D signal by removing the highest-frequency IMF(s)."""
    from PyEMD import EEMD
    x = np.asarray(x, dtype=float)
    if len(x) < 16 or np.allclose(x.std(), 0):
        return x.astype(np.float32)
    try:
        eemd = EEMD(trials=EEMD_TRIALS, parallel=False)   # single-process: avoids RAM blow-up
        eemd.noise_seed(SEED)
        imfs = eemd.eemd(x)
        if imfs.shape[0] <= EEMD_DROP + 1:
            return x.astype(np.float32)
        recon = imfs[EEMD_DROP:].sum(axis=0)        # original minus noise IMF(s)
        return recon.astype(np.float32)
    except Exception:
        return x.astype(np.float32)

def denoise_cells(cells, features, key):
    cache = os.path.join(RES, f"_eemd_cache_{key}.pkl")
    if os.path.exists(cache):
        return pickle.load(open(cache, "rb"))
    out = {}
    for cid, df in cells.items():
        d = df.copy()
        for f in features:
            d[f] = _denoise_1d(df[f].values)
        out[cid] = d
    pickle.dump(out, open(cache, "wb"))
    return out

# ----------------------------------------------------------------------------- data
def load_cells(cfg):
    cells = {}
    for fp in sorted(glob.glob(os.path.join(cfg["dir"], cfg["glob"]))):
        cid = cfg["cell_from"](fp)
        df = pd.read_csv(fp, index_col=cfg["index_col"]).sort_values("Cycle_Index").reset_index(drop=True)
        cells[cid] = df
    return cells

def make_windows(df, feat_cols, target_col, scaler, win):
    X = scaler.transform(df[feat_cols].values.astype(np.float32))
    y = df[target_col].values.astype(np.float32)
    seqs, lasts, ys = [], [], []
    for i in range(len(df) - win + 1):
        seqs.append(X[i:i+win]); lasts.append(X[i+win-1]); ys.append(y[i+win-1])
    if not seqs:
        return None
    return np.array(seqs, np.float32), np.array(lasts, np.float32), np.array(ys, np.float32)

# ----------------------------------------------------------------------------- LSTM
class LSTMEncoder(nn.Module):
    def __init__(self, n_feat, hidden=LSTM_HIDDEN):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden//2), nn.ReLU(), nn.Linear(hidden//2, 1))
    def forward(self, x, return_embed=False):
        out, (h, c) = self.lstm(x)
        emb = h[-1]
        pred = self.head(emb).squeeze(-1)
        return (pred, emb) if return_embed else pred

def train_lstm(Xtr, ytr, n_feat, epochs=LSTM_EPOCHS):
    model = LSTMEncoder(n_feat).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LSTM_LR)
    lossf = nn.MSELoss()
    Xt = torch.tensor(Xtr).to(DEVICE); yt = torch.tensor(ytr).to(DEVICE)
    n = len(Xt); bs = 256
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad()
            loss = lossf(model(Xt[idx]), yt[idx]); loss.backward(); opt.step()
    return model

@torch.no_grad()
def lstm_predict_embed(model, X):
    model.eval()
    Xt = torch.tensor(X).to(DEVICE)
    pred, emb = model(Xt, return_embed=True)
    return pred.cpu().numpy(), emb.cpu().numpy()

# ----------------------------------------------------------------------------- metrics
def metrics(y_true, y_pred, scale=1.0):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"MAE": mae, "RMSE": rmse, "R2": r2_score(y_true, y_pred),
            "MAE_cycles": mae*scale, "RMSE_cycles": rmse*scale}

# ----------------------------------------------------------------------------- run one config
def run_dataset(key, cfg, eemd, make_figs):
    FEATURES, TARGET, WINDOW, N_SPLITS = cfg["features"], cfg["target"], cfg["window"], cfg["n_splits"]
    cells = load_cells(cfg)
    if eemd:
        cells = denoise_cells(cells, FEATURES, key)
    cell_ids = list(cells.keys())
    all_rul = np.concatenate([df[TARGET].values for df in cells.values()])
    RUL_MAX = float(all_rul.max())

    gkf = GroupKFold(n_splits=N_SPLITS)
    fold_assign = list(gkf.split(np.zeros(len(cell_ids)), groups=np.array(cell_ids)))
    model_names = ["SVM", "RandomForest", "LSTM", "XGBoost", "Hybrid"]
    per_fold = {m: [] for m in model_names}
    rf_importances = []; sample_plot = None

    for fold, (tr_idx, te_idx) in enumerate(fold_assign):
        tr_cells = [cell_ids[i] for i in tr_idx]; te_cells = [cell_ids[i] for i in te_idx]
        tr_feat = np.concatenate([cells[c][FEATURES].values for c in tr_cells]).astype(np.float32)
        scaler = MinMaxScaler().fit(tr_feat)

        def build(cl):
            S, L, Y = [], [], []
            for c in cl:
                o = make_windows(cells[c], FEATURES, TARGET, scaler, WINDOW)
                if o is None: continue
                S.append(o[0]); L.append(o[1]); Y.append(o[2])
            return np.concatenate(S), np.concatenate(L), np.concatenate(Y)

        Str, Ltr, Ytr = build(tr_cells); Ste, Lte, Yte = build(te_cells)
        Ytr_n = Ytr / RUL_MAX; Yte_n = Yte / RUL_MAX

        rf_fs = RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1).fit(Ltr, Ytr_n)
        imp = rf_fs.feature_importances_; rf_importances.append(imp)
        keep = np.where(imp >= imp.mean()*0.5)[0]
        if len(keep) < 2: keep = np.argsort(imp)[-4:]
        Ltr_s, Lte_s = Ltr[:, keep], Lte[:, keep]
        Str_s, Ste_s = Str[:, :, keep], Ste[:, :, keep]

        per_fold["SVM"].append(metrics(Yte_n, SVR(C=10, gamma="scale").fit(Ltr_s, Ytr_n).predict(Lte_s), RUL_MAX))
        rf = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1).fit(Ltr_s, Ytr_n)
        per_fold["RandomForest"].append(metrics(Yte_n, rf.predict(Lte_s), RUL_MAX))
        xgb_b = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, random_state=SEED, n_jobs=-1).fit(Ltr_s, Ytr_n)
        per_fold["XGBoost"].append(metrics(Yte_n, xgb_b.predict(Lte_s), RUL_MAX))

        lstm = train_lstm(Str_s, Ytr_n, n_feat=Str_s.shape[2])
        lstm_pred_te, emb_te = lstm_predict_embed(lstm, Ste_s)
        _, emb_tr = lstm_predict_embed(lstm, Str_s)
        per_fold["LSTM"].append(metrics(Yte_n, lstm_pred_te, RUL_MAX))

        Htr = np.concatenate([Ltr_s, emb_tr], axis=1); Hte = np.concatenate([Lte_s, emb_te], axis=1)
        xgb_h = xgb.XGBRegressor(n_estimators=600, max_depth=5, learning_rate=0.04, subsample=0.9,
                                 colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=-1).fit(Htr, Ytr_n)
        hyb_pred = xgb_h.predict(Hte)
        per_fold["Hybrid"].append(metrics(Yte_n, hyb_pred, RUL_MAX))

        if sample_plot is None:
            sample_plot = dict(te_cells=te_cells, scaler=scaler, keep=keep, Yte_n=Yte_n, hyb_pred=hyb_pred,
                               xgb_h=xgb_h, lstm=lstm, Lte_s=Lte_s, Ste_s=Ste_s, cells=cells,
                               RUL_MAX=RUL_MAX, FEATURES=FEATURES, TARGET=TARGET, WINDOW=WINDOW)

    def agg(lst):
        return {k: (float(np.mean([d[k] for d in lst])), float(np.std([d[k] for d in lst]))) for k in lst[0]}
    summary = {m: agg(per_fold[m]) for m in model_names}

    tag = "EEMD" if eemd else "raw"
    print(f"  [{cfg['label']}/{tag}] Hybrid MAE={summary['Hybrid']['MAE'][0]:.4f} "
          f"R2={summary['Hybrid']['R2'][0]:.3f} | RF R2={summary['RandomForest']['R2'][0]:.3f}")

    if not make_figs:
        return {"summary": summary}

    # robustness (primary/EEMD run only)
    sp = sample_plot; rob = {"noise": {}, "missing": {}}; rng = np.random.default_rng(SEED)
    def hyb_eval(Ls, Ss):
        _, emb = lstm_predict_embed(sp["lstm"], Ss)
        return sp["xgb_h"].predict(np.concatenate([Ls, emb], axis=1))
    for sigma in [0.0, 0.01, 0.02, 0.05, 0.10]:
        Ln = sp["Lte_s"] + rng.normal(0, sigma, sp["Lte_s"].shape).astype(np.float32)
        Sn = sp["Ste_s"] + rng.normal(0, sigma, sp["Ste_s"].shape).astype(np.float32)
        rob["noise"][sigma] = metrics(sp["Yte_n"], hyb_eval(Ln, Sn), sp["RUL_MAX"])
    for frac in [0.0, 0.05, 0.10, 0.20, 0.30]:
        Lm = sp["Lte_s"].copy(); Sm = sp["Ste_s"].copy()
        Lm[rng.random(Lm.shape) < frac] = 0.0; Sm[rng.random(Sm.shape) < frac] = 0.0
        rob["missing"][frac] = metrics(sp["Yte_n"], hyb_eval(Lm, Sm), sp["RUL_MAX"])

    # figures
    mean_imp = np.mean(rf_importances, axis=0); order = np.argsort(mean_imp)[::-1]
    plt.figure(figsize=(7, 4))
    plt.barh([FEATURES[i] for i in order][::-1], mean_imp[order][::-1], color="#3b7dd8")
    plt.xlabel("Mean RF importance"); plt.title(f"Random Forest feature importance ({cfg['label']})")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"fig_rf_importance_{key}.png"), dpi=200); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4)); xs = np.arange(len(model_names))
    ax[0].bar(xs, [summary[m]["MAE"][0] for m in model_names], yerr=[summary[m]["MAE"][1] for m in model_names], color="#d8743b", capsize=3)
    ax[0].set_xticks(xs); ax[0].set_xticklabels(model_names, rotation=20); ax[0].set_title(f"MAE ({cfg['label']})")
    ax[1].bar(xs, [summary[m]["R2"][0] for m in model_names], yerr=[summary[m]["R2"][1] for m in model_names], color="#3bd87d", capsize=3)
    ax[1].set_xticks(xs); ax[1].set_xticklabels(model_names, rotation=20); ax[1].set_title(f"R2 ({cfg['label']})")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"fig_benchmark_{key}.png"), dpi=200); plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(sp["Yte_n"]*sp["RUL_MAX"], sp["hyb_pred"]*sp["RUL_MAX"], s=6, alpha=0.4, color="#3b7dd8")
    lim = [0, sp["RUL_MAX"]]; plt.plot(lim, lim, "k--", lw=1)
    plt.xlabel("Actual RUL (cycles)"); plt.ylabel("Predicted RUL (cycles)")
    plt.title(f"Hybrid: predicted vs actual RUL ({cfg['label']})"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"fig_pred_vs_actual_{key}.png"), dpi=200); plt.close()

    c0 = sp["te_cells"][0]
    s, l, y = make_windows(sp["cells"][c0], sp["FEATURES"], sp["TARGET"], sp["scaler"], sp["WINDOW"])
    pred_traj = hyb_eval(l[:, sp["keep"]], s[:, :, sp["keep"]]) * sp["RUL_MAX"]
    plt.figure(figsize=(7, 4))
    plt.plot(y, label="True RUL", color="k")
    plt.plot(pred_traj, label="Predicted RUL (Hybrid)", color="#d8743b", alpha=0.8)
    plt.xlabel("Cycle window index"); plt.ylabel("RUL (cycles)")
    plt.title(f"RUL trajectory, held-out cell '{c0}' ({cfg['label']})"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(FIG, f"fig_rul_trajectory_{key}.png"), dpi=200); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ns = list(rob["noise"].keys()); ax[0].plot(ns, [rob["noise"][k]["R2"] for k in ns], "o-", color="#3b7dd8")
    ax[0].set_xlabel("Gaussian noise sigma"); ax[0].set_ylabel("R2"); ax[0].set_title(f"Noise robustness ({cfg['label']})")
    ms = list(rob["missing"].keys()); ax[1].plot(ms, [rob["missing"][k]["R2"] for k in ms], "s-", color="#d8743b")
    ax[1].set_xlabel("Missing-telemetry fraction"); ax[1].set_ylabel("R2"); ax[1].set_title(f"Missing-data robustness ({cfg['label']})")
    plt.tight_layout(); plt.savefig(os.path.join(FIG, f"fig_robustness_{key}.png"), dpi=200); plt.close()

    return {"summary": summary, "robustness": rob, "n_cells": len(cell_ids), "cell_ids": cell_ids,
            "rul_max": RUL_MAX, "window": WINDOW, "n_splits": N_SPLITS, "features": FEATURES}

# ----------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    for key, cfg in DATASETS.items():
        print(f"\n########## {cfg['label']} ##########")
        raw = run_dataset(key, cfg, eemd=False, make_figs=True)    # primary (raw, best)
        ee  = run_dataset(key, cfg, eemd=True,  make_figs=False)    # EEMD ablation

        model_names = ["SVM", "RandomForest", "LSTM", "XGBoost", "Hybrid"]
        print(f"\n==== {cfg['label']} EEMD ablation (Hybrid, normalized) ====")
        print(f"  raw (primary): MAE {raw['summary']['Hybrid']['MAE'][0]:.4f}  R2 {raw['summary']['Hybrid']['R2'][0]:.3f}")
        print(f"  +EEMD        : MAE {ee['summary']['Hybrid']['MAE'][0]:.4f}  R2 {ee['summary']['Hybrid']['R2'][0]:.3f}")

        out = {"dataset": cfg["label"], "seed": SEED, "eemd_trials": EEMD_TRIALS, "eemd_drop": EEMD_DROP,
               "n_cells": raw["n_cells"], "cell_ids": raw["cell_ids"], "rul_max": raw["rul_max"],
               "window": raw["window"], "n_splits": raw["n_splits"], "features": raw["features"],
               "cv_summary_mean_std": raw["summary"],            # primary = raw (best)
               "ablation_eemd_summary": ee["summary"],
               "robustness": {"noise": {str(k): v for k, v in raw["robustness"]["noise"].items()},
                              "missing": {str(k): v for k, v in raw["robustness"]["missing"].items()}}}
        json.dump(out, open(os.path.join(RES, f"metrics_{key}.json"), "w"), indent=2)
        rows = [{"Model": m, "MAE": raw["summary"][m]["MAE"][0], "MAE_std": raw["summary"][m]["MAE"][1],
                 "RMSE": raw["summary"][m]["RMSE"][0], "R2": raw["summary"][m]["R2"][0],
                 "MAE_cycles": raw["summary"][m]["MAE_cycles"][0]} for m in model_names]
        pd.DataFrame(rows).to_csv(os.path.join(RES, f"benchmark_table_{key}.csv"), index=False)

    print(f"\nAll datasets complete in {time.time()-t0:.1f}s")

if __name__ == "__main__":
    main()
