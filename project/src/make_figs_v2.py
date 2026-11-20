"""Figures for the v2 paper (seed 42), built with the same functions as run_v2.py.

python src/make_figs_v2.py --out results_v2/figures
Writes, per dataset (hnei_clip, nasa_eol14):
  fig_v2_benchmark_<k>.png   MAE (cycles) and R2 per model, fold SD error bars
  fig_v2_traj_<k>.png        true vs predicted RUL for the first held-out cell (hybrid + XGBoost)
  fig_v2_rfimp_<k>.png       RF importance averaged over folds
  fig_v2_noise_<k>.png       R2 vs Gaussian noise for hybrid / XGBoost / RF (all folds)
"""
import os, sys, argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_v2 as R
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
import xgboost as xgb
import torch

SHOW = ["SVM", "RandomForest", "LSTM", "XGBoost (matched)", R.HYB]
LABEL = {"SVM": "SVM", "RandomForest": "RF", "LSTM": "LSTM",
         "XGBoost (matched)": "XGBoost", R.HYB: "Hybrid"}


def fold_models(cells, feats, win, k, seed, clip):
    """Re-runs the v2 fold loop for seed 42 and returns what the figures need."""
    np.random.seed(seed); torch.manual_seed(seed)
    ids = list(cells)
    folds = list(GroupKFold(n_splits=k).split(np.zeros(len(ids)), groups=np.array(ids)))
    imps, traj = [], None
    noise = {m: {} for m in [R.HYB, "XGBoost (matched)", "RandomForest"]}
    rng = np.random.default_rng(seed)
    for fi, (tr_i, te_i) in enumerate(folds):
        tr = [ids[i] for i in tr_i]; te = [ids[i] for i in te_i]
        raw = {c: cells[c][feats].values.astype(np.float64) for c in ids}
        if clip:
            pool = np.concatenate([raw[c] for c in tr])
            lo, hi = np.percentile(pool, 1, axis=0), np.percentile(pool, 99, axis=0)
            raw = {c: np.clip(v, lo, hi) for c, v in raw.items()}
        sc = MinMaxScaler().fit(np.concatenate([raw[c] for c in tr]))
        CX = {c: sc.transform(raw[c]).astype(np.float32) for c in ids}
        CY = {c: cells[c]["RUL"].values.astype(np.float32) for c in ids}
        Str, Ltr, Ytr, tr_idx = R.build(CX, CY, tr, win)
        scale = float(Ytr.max()); ytr = Ytr / scale
        fs = RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1).fit(Ltr, ytr)
        imp = fs.feature_importances_; imps.append(imp)
        keep = np.where(imp >= imp.mean() * 0.5)[0]
        if len(keep) < 2:
            keep = np.argsort(imp)[-4:]
        Ltr_s, Str_s = Ltr[:, keep], Str[:, :, keep]
        rf = RandomForestRegressor(n_estimators=300, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        xm = xgb.XGBRegressor(**R.HYB_PARAMS, random_state=seed, n_jobs=-1).fit(Ltr_s, ytr)
        lstm = R.train_lstm(Str_s, ytr)
        oof = np.zeros(len(ytr), np.float32)
        trw = [c for c in tr if c in tr_idx]
        for a, b in GroupKFold(n_splits=min(3, len(trw))).split(np.zeros(len(trw)), groups=np.array(trw)):
            rtr = np.concatenate([np.arange(*tr_idx[trw[i]]) for i in a])
            rva = np.concatenate([np.arange(*tr_idx[trw[i]]) for i in b])
            oof[rva] = R.embed(R.train_lstm(Str_s[rtr], ytr[rtr]), Str_s[rva])[0]
        h = xgb.XGBRegressor(**R.HYB_PARAMS, random_state=seed, n_jobs=-1).fit(
            np.concatenate([Ltr_s, oof[:, None]], 1), ytr)

        def predict(PX, cl):
            S, L, Y, _ = R.build(PX, CY, cl, win)
            Ls = L[:, keep]; lp = R.embed(lstm, S[:, :, keep])[0]
            return Y, {R.HYB: h.predict(np.concatenate([Ls, lp[:, None]], 1)) * scale,
                       "XGBoost (matched)": xm.predict(Ls) * scale, "RandomForest": rf.predict(Ls) * scale}

        if traj is None:
            Y, P = predict(CX, [te[0]]); traj = (te[0], Y, P)
        for s in [0.0, 0.01, 0.02, 0.05, 0.10]:
            PX = {c: R.perturb_noise(CX[c], s, rng) for c in te}
            Y, P = predict(PX, te)
            for m, p in P.items():
                noise[m].setdefault(s, []).append(R.r2_score(Y, p))
    return np.mean(imps, 0), traj, noise


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="results_v2/figures")
    ap.add_argument("--summary", default="results_v2/summary_v2.json")
    a = ap.parse_args()
    out = os.path.join(R.ROOT, a.out); os.makedirs(out, exist_ok=True)
    import json
    summ = json.load(open(os.path.join(R.ROOT, a.summary)))
    cfg = {"hnei_clip": ("HNEI", R.load_hnei, R.HNEI_FEATS, 10, 5, True),
           "nasa_eol14": ("NASA PCoE", lambda: R.load_nasa(1.4), R.NASA_FEATS, 5, 4, False)}
    plt.rcParams.update({"font.size": 9})
    for key, (lab, loader, feats, win, k, clip) in cfg.items():
        cells, _ = loader()
        runs = summ[key]["per_fold"][0]   # seed 42
        fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8)); xs = np.arange(len(SHOW))
        for j, (met, col) in enumerate([("MAE_cyc", "#d8743b"), ("R2", "#3b7dd8")]):
            mu = [np.mean([d[met] for d in runs[m]]) for m in SHOW]
            sd = [np.std([d[met] for d in runs[m]]) for m in SHOW]
            ax[j].bar(xs, mu, yerr=sd, color=col, capsize=3)
            ax[j].set_xticks(xs); ax[j].set_xticklabels([LABEL[m] for m in SHOW], rotation=20)
            ax[j].set_title(f"{'MAE (cycles)' if met == 'MAE_cyc' else 'R$^2$'} — {lab}")
            if met == "R2":
                ax[j].set_ylim(min(0, min(mu) - 0.1), 1.0)
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_v2_benchmark_{key}.png"), dpi=220); plt.close()

        imp, traj, noise = fold_models(cells, feats, win, k, 42, clip)
        o = np.argsort(imp)
        plt.figure(figsize=(5.2, 2.8))
        plt.barh([feats[i] for i in o], imp[o], color="#3b7dd8")
        plt.xlabel("Mean RF importance"); plt.title(f"RF feature importance ({lab})")
        plt.tight_layout(); plt.savefig(os.path.join(out, f"fig_v2_rfimp_{key}.png"), dpi=220); plt.close()

        c0, Y, P = traj
        plt.figure(figsize=(5.2, 2.9))
        plt.plot(Y, "k", label="True RUL")
        plt.plot(P[R.HYB], color="#d8743b", alpha=0.85, label="Hybrid")
        plt.plot(P["XGBoost (matched)"], color="#3b7dd8", alpha=0.6, lw=0.8, label="XGBoost")
        plt.xlabel("Window index"); plt.ylabel("RUL (cycles)")
        plt.title(f"Held-out cell {c0} ({lab})"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_v2_traj_{key}.png"), dpi=220); plt.close()

        plt.figure(figsize=(5.2, 2.8))
        for m, col in [(R.HYB, "#d8743b"), ("XGBoost (matched)", "#3b7dd8"), ("RandomForest", "#3bd87d")]:
            ss = sorted(noise[m]); plt.plot(ss, [np.mean(noise[m][s]) for s in ss], "o-", color=col, label=LABEL[m])
        plt.xlabel("Gaussian noise $\\sigma$ (scaled units)"); plt.ylabel("R$^2$ (mean over folds)")
        plt.title(f"Noise robustness ({lab})"); plt.legend(); plt.tight_layout()
        plt.savefig(os.path.join(out, f"fig_v2_noise_{key}.png"), dpi=220); plt.close()
        print("figures done:", key, flush=True)


if __name__ == "__main__":
    main()
