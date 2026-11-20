# v2 results (fixed pipeline)

Changes vs paper: OOF stacking of the LSTM prediction, matched XGBoost budget, fold-wise target scale, multi-seed, coupled all-fold robustness. Normalized errors = cycles / global max RUL (reporting only).

### HNEI (14 cells, 5-fold)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.140 ± 0.000 | 0.220 | 0.286 ± 0.000 [0.435] | 159.0 ± 0.0 [70.4] |
| RandomForest | 0.036 ± 0.000 | 0.050 | 0.967 ± 0.000 [0.010] | 40.8 ± 0.0 [6.4] |
| LSTM | 0.201 ± 0.001 | 0.236 | 0.214 ± 0.008 [0.362] | 227.5 ± 1.0 [88.7] |
| XGBoost (orig) | 0.037 ± 0.001 | 0.053 | 0.963 ± 0.001 [0.012] | 42.0 ± 0.7 [9.3] |
| XGBoost (matched) | 0.037 ± 0.000 | 0.053 | 0.964 ± 0.001 [0.012] | 41.9 ± 0.6 [9.1] |
| Hybrid (in-sample emb) | 0.033 ± 0.000 | 0.046 | 0.973 ± 0.000 [0.008] | 36.9 ± 0.2 [6.3] |
| Hybrid (OOF stack) | 0.056 ± 0.020 | 0.076 | 0.913 ± 0.059 [0.032] | 63.1 ± 23.0 [17.7] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 14 | +20.72 | 0/14 | 0.0001 |
| Hybrid(OOF stack) vs RandomForest | 14 | +22.25 | 2/14 | 0.0009 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 14 | +26.02 | 0/14 | 0.0001 |
| XGBoost(matched) vs XGBoost(orig) | 14 | -0.17 | 10/14 | 0.0295 |

#### HNEI (14 cells, 5-fold) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.937 | 0.049 | 0.937 | 0.049 | 0.937 | 0.049 |
| σ=0.01 / 5% | -0.607 | 0.281 | 0.936 | 0.049 | 0.888 | 0.060 |
| σ=0.02 / 10% | -0.677 | 0.288 | 0.936 | 0.049 | 0.811 | 0.075 |
| σ=0.05 / 20% | -0.876 | 0.308 | 0.937 | 0.049 | 0.611 | 0.109 |
| σ=0.10 / 30% | -1.082 | 0.331 | 0.936 | 0.050 | 0.376 | 0.142 |

#### HNEI (14 cells, 5-fold) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.963 | 0.037 | 0.963 | 0.037 | 0.963 | 0.037 |
| σ=0.01 / 5% | -0.426 | 0.275 | 0.962 | 0.037 | 0.928 | 0.047 |
| σ=0.02 / 10% | -0.441 | 0.275 | 0.962 | 0.038 | 0.889 | 0.058 |
| σ=0.05 / 20% | -0.516 | 0.283 | 0.963 | 0.037 | 0.806 | 0.080 |
| σ=0.10 / 30% | -0.543 | 0.287 | 0.964 | 0.037 | 0.710 | 0.102 |

#### HNEI (14 cells, 5-fold) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.967 | 0.036 | 0.967 | 0.036 | 0.967 | 0.036 |
| σ=0.01 / 5% | -0.721 | 0.301 | 0.967 | 0.036 | 0.900 | 0.049 |
| σ=0.02 / 10% | -0.780 | 0.306 | 0.963 | 0.037 | 0.829 | 0.063 |
| σ=0.05 / 20% | -0.788 | 0.307 | 0.965 | 0.037 | 0.666 | 0.091 |
| σ=0.10 / 30% | -0.839 | 0.313 | 0.962 | 0.037 | 0.470 | 0.122 |


### HNEI, features clipped to train 1-99th pct

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.048 ± 0.001 | 0.062 | 0.949 ± 0.000 [0.019] | 54.7 ± 0.6 [12.7] |
| RandomForest | 0.038 ± 0.000 | 0.057 | 0.958 ± 0.000 [0.013] | 43.5 ± 0.2 [7.3] |
| LSTM | 0.045 ± 0.001 | 0.055 | 0.959 ± 0.001 [0.019] | 50.5 ± 1.5 [13.9] |
| XGBoost (orig) | 0.038 ± 0.001 | 0.056 | 0.960 ± 0.001 [0.016] | 43.0 ± 0.7 [10.1] |
| XGBoost (matched) | 0.038 ± 0.000 | 0.056 | 0.959 ± 0.001 [0.016] | 43.0 ± 0.5 [9.8] |
| Hybrid (in-sample emb) | 0.034 ± 0.000 | 0.047 | 0.972 ± 0.001 [0.008] | 38.5 ± 0.5 [6.2] |
| Hybrid (OOF stack) | 0.035 ± 0.000 | 0.047 | 0.972 ± 0.000 [0.008] | 39.1 ± 0.2 [5.1] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 14 | -4.22 | 10/14 | 0.0134 |
| Hybrid(OOF stack) vs RandomForest | 14 | -4.53 | 11/14 | 0.0052 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 14 | +0.54 | 6/14 | 0.4263 |
| XGBoost(matched) vs XGBoost(orig) | 14 | -0.06 | 8/14 | 0.5016 |

#### HNEI, features clipped to train 1-99th pct — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.972 | 0.035 | 0.972 | 0.035 | 0.972 | 0.035 |
| σ=0.01 / 5% | 0.848 | 0.085 | 0.968 | 0.036 | 0.960 | 0.040 |
| σ=0.02 / 10% | 0.860 | 0.082 | 0.964 | 0.037 | 0.947 | 0.046 |
| σ=0.05 / 20% | 0.823 | 0.091 | 0.960 | 0.038 | 0.901 | 0.062 |
| σ=0.10 / 30% | 0.700 | 0.116 | 0.949 | 0.040 | 0.808 | 0.088 |

#### HNEI, features clipped to train 1-99th pct — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.959 | 0.038 | 0.959 | 0.038 | 0.959 | 0.038 |
| σ=0.01 / 5% | 0.496 | 0.157 | 0.959 | 0.038 | 0.904 | 0.051 |
| σ=0.02 / 10% | 0.472 | 0.162 | 0.957 | 0.039 | 0.841 | 0.065 |
| σ=0.05 / 20% | 0.406 | 0.172 | 0.952 | 0.039 | 0.681 | 0.094 |
| σ=0.10 / 30% | 0.235 | 0.196 | 0.955 | 0.039 | 0.494 | 0.126 |

#### HNEI, features clipped to train 1-99th pct — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.958 | 0.039 | 0.958 | 0.039 | 0.958 | 0.039 |
| σ=0.01 / 5% | -0.004 | 0.208 | 0.956 | 0.039 | 0.925 | 0.046 |
| σ=0.02 / 10% | -0.039 | 0.212 | 0.953 | 0.039 | 0.879 | 0.054 |
| σ=0.05 / 20% | 0.086 | 0.204 | 0.948 | 0.040 | 0.741 | 0.077 |
| σ=0.10 / 30% | 0.087 | 0.212 | 0.948 | 0.040 | 0.567 | 0.103 |


### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.149 ± 0.000 | 0.184 | 0.225 ± 0.001 [0.629] | 24.8 ± 0.0 [11.5] |
| RandomForest | 0.097 ± 0.001 | 0.129 | 0.664 ± 0.005 [0.226] | 16.2 ± 0.1 [10.8] |
| LSTM | 0.123 ± 0.013 | 0.146 | 0.539 ± 0.100 [0.193] | 20.6 ± 2.1 [8.3] |
| XGBoost (orig) | 0.113 ± 0.002 | 0.150 | 0.540 ± 0.012 [0.304] | 18.9 ± 0.4 [10.4] |
| XGBoost (matched) | 0.113 ± 0.002 | 0.150 | 0.539 ± 0.011 [0.305] | 19.0 ± 0.4 [10.7] |
| Hybrid (in-sample emb) | 0.100 ± 0.002 | 0.134 | 0.644 ± 0.013 [0.232] | 16.8 ± 0.3 [11.1] |
| Hybrid (OOF stack) | 0.091 ± 0.004 | 0.115 | 0.715 ± 0.027 [0.259] | 15.2 ± 0.6 [11.5] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 4 | -3.79 | 4/4 | 0.1250 |
| Hybrid(OOF stack) vs RandomForest | 4 | -1.03 | 2/4 | 0.6250 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 4 | -1.60 | 2/4 | 0.6250 |
| XGBoost(matched) vs XGBoost(orig) | 4 | +0.02 | 2/4 | 1.0000 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.687 | 0.093 | 0.687 | 0.093 | 0.687 | 0.093 |
| σ=0.01 / 5% | 0.683 | 0.094 | 0.688 | 0.093 | 0.626 | 0.101 |
| σ=0.02 / 10% | 0.677 | 0.095 | 0.688 | 0.092 | 0.577 | 0.107 |
| σ=0.05 / 20% | 0.638 | 0.103 | 0.690 | 0.092 | 0.417 | 0.126 |
| σ=0.10 / 30% | 0.566 | 0.116 | 0.696 | 0.091 | 0.276 | 0.141 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.548 | 0.112 | 0.548 | 0.112 | 0.548 | 0.112 |
| σ=0.01 / 5% | 0.561 | 0.110 | 0.547 | 0.112 | 0.422 | 0.124 |
| σ=0.02 / 10% | 0.546 | 0.113 | 0.550 | 0.111 | 0.320 | 0.137 |
| σ=0.05 / 20% | 0.497 | 0.121 | 0.531 | 0.113 | 0.070 | 0.159 |
| σ=0.10 / 30% | 0.395 | 0.135 | 0.565 | 0.111 | -0.183 | 0.185 |

#### NASA PCoE, EOL 1.4 Ah (paper; B0007 censored) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.668 | 0.096 | 0.668 | 0.096 | 0.668 | 0.096 |
| σ=0.01 / 5% | 0.667 | 0.097 | 0.668 | 0.096 | 0.542 | 0.108 |
| σ=0.02 / 10% | 0.654 | 0.099 | 0.670 | 0.096 | 0.455 | 0.117 |
| σ=0.05 / 20% | 0.604 | 0.109 | 0.669 | 0.096 | 0.220 | 0.136 |
| σ=0.10 / 30% | 0.493 | 0.124 | 0.673 | 0.096 | -0.145 | 0.167 |


### NASA PCoE, EOL 1.5 Ah (no censoring)

Mean over folds, then mean ± SD over 5 seed(s). Fold SD (first seed) in brackets.

| Model | MAE | RMSE | R² | MAE (cycles) |
|---|---|---|---|---|
| SVM | 0.161 ± 0.004 | 0.189 | -0.156 ± 0.015 [1.473] | 20.1 ± 0.5 [10.4] |
| RandomForest | 0.082 ± 0.003 | 0.132 | 0.607 ± 0.030 [0.260] | 10.3 ± 0.4 [4.2] |
| LSTM | 0.104 ± 0.013 | 0.141 | 0.578 ± 0.114 [0.291] | 13.0 ± 1.7 [5.0] |
| XGBoost (orig) | 0.083 ± 0.001 | 0.134 | 0.591 ± 0.011 [0.324] | 10.3 ± 0.1 [5.2] |
| XGBoost (matched) | 0.083 ± 0.001 | 0.134 | 0.591 ± 0.010 [0.323] | 10.4 ± 0.1 [5.1] |
| Hybrid (in-sample emb) | 0.087 ± 0.003 | 0.135 | 0.586 ± 0.023 [0.315] | 10.9 ± 0.4 [4.6] |
| Hybrid (OOF stack) | 0.078 ± 0.005 | 0.122 | 0.688 ± 0.063 [0.098] | 9.8 ± 0.6 [5.3] |

Paired Wilcoxon over held-out cells (per-cell MAE in cycles, averaged over seeds); negative diff = first model better:

| Comparison | pairs | mean diff (cyc) | first better | p |
|---|---|---|---|---|
| Hybrid(OOF stack) vs XGBoost(matched) | 4 | -0.61 | 3/4 | 0.2500 |
| Hybrid(OOF stack) vs RandomForest | 4 | -0.51 | 2/4 | 0.6250 |
| Hybrid(OOF stack) vs Hybrid(in-sample) | 4 | -1.08 | 2/4 | 0.6250 |
| XGBoost(matched) vs XGBoost(orig) | 4 | +0.05 | 1/4 | 0.2500 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, Hybrid (OOF stack), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.770 | 0.071 | 0.770 | 0.071 | 0.770 | 0.071 |
| σ=0.01 / 5% | 0.774 | 0.071 | 0.770 | 0.071 | 0.683 | 0.083 |
| σ=0.02 / 10% | 0.772 | 0.070 | 0.770 | 0.071 | 0.526 | 0.097 |
| σ=0.05 / 20% | 0.758 | 0.075 | 0.774 | 0.071 | 0.295 | 0.121 |
| σ=0.10 / 30% | 0.668 | 0.087 | 0.772 | 0.071 | 0.168 | 0.136 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, XGBoost (matched), mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.579 | 0.083 | 0.579 | 0.083 | 0.579 | 0.083 |
| σ=0.01 / 5% | 0.579 | 0.084 | 0.578 | 0.083 | 0.546 | 0.087 |
| σ=0.02 / 10% | 0.587 | 0.083 | 0.590 | 0.082 | 0.528 | 0.092 |
| σ=0.05 / 20% | 0.573 | 0.088 | 0.573 | 0.081 | 0.472 | 0.099 |
| σ=0.10 / 30% | 0.499 | 0.097 | 0.594 | 0.082 | 0.404 | 0.109 |

#### NASA PCoE, EOL 1.5 Ah (no censoring) — robustness, RandomForest, mean over all folds (first seed)

| Level | Noise R² | Noise MAE | Missing ffill R² | Missing ffill MAE | Missing zero R² | Missing zero MAE |
|---|---|---|---|---|---|---|
| σ=0.00 / 0% | 0.572 | 0.086 | 0.572 | 0.086 | 0.572 | 0.086 |
| σ=0.01 / 5% | 0.594 | 0.084 | 0.569 | 0.086 | 0.533 | 0.090 |
| σ=0.02 / 10% | 0.567 | 0.086 | 0.577 | 0.085 | 0.512 | 0.095 |
| σ=0.05 / 20% | 0.546 | 0.091 | 0.580 | 0.085 | 0.433 | 0.104 |
| σ=0.10 / 30% | 0.532 | 0.097 | 0.581 | 0.085 | 0.317 | 0.117 |



Total time 1840 s; torch 2.15.0+cpu, xgboost 3.2.0.