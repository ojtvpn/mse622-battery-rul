# MSE 622 — Hybrid RF–LSTM–XGBoost battery RUL (Devjyoti Saha)

- `project/paper/main.tex` — IEEE paper source (MiKTeX: pdflatex → bibtex → pdflatex ×2)
- `project/devjyoti_saha (program).ipynb` — notebook behind the paper's numbers
- `project/src/run_v2.py` — fixed pipeline (OOF embeddings, matched XGBoost budget, fold-wise scaling, NASA 1.4/1.5 Ah EOL, multi-seed + Wilcoxon, all-fold coupled robustness)
- `project/data` — HNEI feature CSVs, NASA PCoE .mat + extracted CSVs
- `.github/workflows/experiments.yml` — runs the notebook and v2 on GitHub Actions; results in the run summary and the `results` artifact
- `FINAL SUBMISSION…`, `Final Presentation_Revision1` — submitted packages
