Source: synthetic SSVI factor model (vs synth). Test 2023-03-21 to 2024-08-29 (378 one-day-ahead forecasts). Evaluated 2026-11-29T14:36:47+00:00.

| model | RMSE (vol pts) | MAE | RMSE vs noise-free | DM t vs persistence | days better | surfaces with arb | butterfly cell rate |
|---|---|---|---|---|---|---|---|
| persistence | 1.005 | 0.728 | 0.984 | n/a | n/a | 70.9% | 1.91% |
| pca_var | 0.996 | 0.718 | 0.975 | -1.74 (p=0.082) | 57% | 0.0% | 0.00% |
| ssvi_ar | 0.984 | 0.707 | 0.962 | -8.39 (p=0.000) | 73% | 0.0% | 0.00% |
| cnn | 1.002 | 0.725 | 0.981 | -1.36 (p=0.174) | 52% | 71.4% | 1.91% |
| cnn_arb | 0.991 | 0.715 | 0.970 | -2.98 (p=0.003) | 60% | 0.0% | 0.00% |
| ssvi_mlp | 0.985 | 0.709 | 0.964 | -6.97 (p=0.000) | 80% | 0.0% | 0.00% |

Observed (actual) surfaces with any violation: 70.6% (butterfly cell rate 1.90%, calendar 0.00%).
