# Hybrid RF–LSTM–XGBoost battery RUL (HNICEM 2026, paper 1458)

Code, data and results for:

> D. Saha and M. A. Rosales, "Hybrid Random Forest-LSTM-XGBoost-Based Remaining Useful Life Prognostics for Lithium-Ion Batteries," IEEE HNICEM 2026.

Every number in the paper comes from `src/run_v2.py`. Nothing else in this repository produces results.

## Contents

| Path | What it is |
|---|---|
| `src/run_v2.py` | The full pipeline: data loading, cell-disjoint `GroupKFold`, RF feature selection, LSTM, out-of-fold stacked XGBoost, all baselines, 5 seeds, Wilcoxon tests, robustness study |
| `src/make_figs_v2.py` | Figures 2–4 of the paper, from `results/summary_v2.json` |
| `src/extract_nasa.py` | Builds `data/NASA/nasa_B*.csv` from the NASA PCoE `.mat` files |
| `data/HNEI/` | 14 HNEI cells, one CSV per cell (`Final_Database.csv` is the combined Kaggle table they were split from) |
| `data/NASA/` | NASA PCoE B0005, B0006, B0007, B0018 (`.mat` originals and extracted CSVs) |
| `results/` | Output of the 5-seed GitHub Actions run (run 44653179235) used in the paper: `tables.md` (readable) and `summary_v2.json` (everything) |
| `paper/` | Camera-ready PDF and its LaTeX source |

## Where each paper table lives in `results/tables.md`

| Paper | Section of `results/tables.md` |
|---|---|
| Table II (HNEI benchmark) | "HNEI, only LSTM inputs clipped (trees use raw features)". The paper's "Hybrid" row is `Hybrid (OOF stack)`. |
| Table III (HNEI ablation) | The three HNEI sections: raw, all inputs clipped, only LSTM inputs clipped |
| Table IV (NASA, EOL 1.4 Ah) | "NASA PCoE, EOL 1.4 Ah". The 1.5 Ah numbers in the text are in "NASA PCoE, EOL 1.5 Ah". |
| Table V, Fig. 4 (robustness) | The robustness sub-tables under "HNEI, all inputs clipped to train 1-99th pct" |

`Hybrid (in-sample emb)` is kept only as a comparison. Its training embeddings come from an LSTM that has already fit those same cells, so its slightly better score may partly reflect that overlap. The paper reports the out-of-fold stack (Sec. III-B).

## Reproduce

Python 3.11, CPU only. From the repository root:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install numpy pandas scipy scikit-learn xgboost matplotlib

# quick check, a few minutes: 1 seed, 1 epoch
python src/run_v2.py --seeds 42 --epochs 1 --datasets nasa_eol14,hnei_cliplstm --out smoke

# the paper's run: 5 seeds, about 45 minutes on a GitHub Actions runner
python src/run_v2.py --seeds 42,7,123,2024,31 --out results_v2

# figures
python src/make_figs_v2.py --summary results_v2/summary_v2.json --out results_v2/figures
```

The same steps run in `.github/workflows/experiments.yml`. A push runs the quick check. **Actions → experiments → Run workflow** runs the full 5-seed pipeline and uploads the tables as the `results` artifact.

## Data sources

- HNEI: Hawaii Natural Energy Institute cycling data, processed cycle-level features from [Kaggle](https://www.kaggle.com/datasets/ignaciovinuales/battery-remaining-useful-life-rul).
- NASA: Ames Prognostics Center of Excellence battery data set (B. Saha and K. Goebel, 2007).

## Earlier coursework

This repository started as MSE 622 coursework. That material (old notebook, slide decks, first paper draft) used an earlier pipeline whose numbers differ from the paper. It is not on `main`. It is kept, unchanged, at the git tag [`mse622-coursework-archive`](../../tree/mse622-coursework-archive).
