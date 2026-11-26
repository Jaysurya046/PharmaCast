# PharmaCast Evaluation Results

All figures below are traceable to `outputs/model_comparison.csv`, `outputs/backtest_summary.csv`, and `outputs/feature_importance.csv`.

## 1. Phase 3 — Rolling One-Step-Ahead Test Evaluation (`2018-12-01` to `2019-10-08`)

| Category | SN MAE | RF MAE | SN RMSE | RF RMSE | RMSE Impr. | SN sMAPE (%) | RF sMAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M01AB` | 3.1604 | 2.2999 | 4.0527 | 2.9466 | +27.29% | 64.34 | 47.24 |
| `M01AE` | 2.2140 | 1.6851 | 2.8685 | 2.1929 | +23.55% | 66.38 | 48.83 |
| `N02BA` | 2.1304 | 1.5962 | 2.7050 | 2.0193 | +25.35% | 78.45 | 56.01 |
| `N02BE` | 12.0280 | 9.2766 | 16.4276 | 12.3137 | +25.04% | 44.91 | 33.87 |
| `N05B` | 4.4564 | 3.1573 | 5.7540 | 4.1572 | +27.75% | 58.65 | 41.18 |
| `N05C` | 1.0737 | 0.8508 | 1.6320 | 1.1550 | +29.23% | **104.42** | **158.46** |
| `R03` | 7.6923 | 5.6407 | 10.8266 | 7.9383 | +26.68% | 114.56 | 88.46 |
| `R06` | 2.4150 | 1.7145 | 3.2123 | 2.2803 | +29.01% | 77.60 | 58.71 |
| **Macro Avg** | **4.3963** | **3.2776** | **5.9348** | **4.3754** | **+26.28%** | **76.16** | **66.60** |

## 2. Phase 4 — Rolling-Origin 30-Day Recursive Backtest (`41` Weekly Origins, `2018-12-01` to `2019-09-07`)

### Overall Category Performance (`All (1-30)`)

| Category | RF MAE | SN MAE | RF RMSE | SN RMSE | RF sMAPE (%) | SN sMAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `M01AB` | 2.2531 | 3.1057 | 2.8980 | 3.9763 | 45.75 | 63.80 |
| `M01AE` | 1.7122 | 2.4072 | 2.2397 | 3.0803 | 49.08 | 70.31 |
| `N02BA` | 1.5688 | 2.0910 | 1.9911 | 2.6907 | 54.51 | 76.80 |
| `N02BE` | 9.9213 | 13.5686 | 13.4690 | 18.6482 | 35.78 | 49.55 |
| `N05B` | 3.1520 | 4.4272 | 4.0427 | 5.7084 | 41.51 | 58.69 |
| `N05C` | 0.8268 | 1.0821 | 1.1430 | 1.6308 | **159.27** | **108.65** |
| `R03` | 5.5320 | 7.9404 | 8.0121 | 11.1738 | 88.10 | 116.09 |
| `R06` | 1.8969 | 2.5377 | 2.5376 | 3.3518 | 60.38 | 78.50 |
| **Macro Avg** | **3.3579** | **4.6450** | **4.5416** | **6.2825** | **66.80** | **77.80** |

### Horizon-Band Macro-Average Progression

| Horizon Band | RF MAE | SN MAE | RF RMSE | SN RMSE | RF sMAPE (%) | SN sMAPE (%) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `1–7` | 3.2781 | 4.4041 | 4.4090 | 5.9403 | 66.55 | 77.14 |
| `8–14` | 3.3209 | 4.5392 | 4.4484 | 6.0797 | 66.57 | 78.69 |
| `15–21` | 3.3708 | 4.6909 | 4.5663 | 6.3616 | 66.93 | 77.24 |
| `22–30` | 3.4388 | 4.8789 | 4.6835 | 6.5922 | 67.05 | 78.05 |
| `All (1–30)` | **3.3579** | **4.6450** | **4.5416** | **6.2825** | **66.80** | **77.80** |

## 3. Feature Importance (Mean Across 8 Categories, Non-Causal)

Top features by mean Gini importance: `rolling_mean_28` (`0.2303`), `rolling_mean_7` (`0.2036`), `day_of_month` (`0.1025`), `lag_14` (`0.0810`), `lag_7` (`0.0803`), `lag_28` (`0.0793`), `lag_1` (`0.0788`). On held-out validation permutation importance, `rolling_mean_7` (`+0.0472`), `rolling_mean_28` (`+0.0343`), `month` (`+0.0123`), and `day_of_week` (`+0.0116`) show the largest positive predictive contributions.
