# Seventh optimizer: `lw-min-c`, minimum variance, no short sales, on the Ledoit-Wolf covariance

Bootstrap draws: 4999. 120-month window. Written by `scripts/robustness.py`.
Sharpe ratios are monthly; p-values are two-sided against `ew`: Jobson-Korkie with
Memmel's correction, then the bootstrap with blocks of 6.

## Paper's sample

| rule | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
|---|---|---|---|---|
| ew | 0.1353 | 0.2347 | 0.1613 | 0.1745 |
| min-c | 0.1445 (0.76, 0.78) | 0.2574 (0.51, 0.56) | 0.1554 (0.76, 0.74) | 0.3649 (0.00, 0.00) |
| lw-min | 0.1565 (0.53, 0.53) | 0.2598 (0.40, 0.46) | 0.2582 (0.01, 0.01) | 0.3585 (0.00, 0.00) |
| lw-min-c | 0.1486 (0.64, 0.66) | 0.2598 (0.40, 0.46) | 0.1630 (0.92, 0.92) | 0.3679 (0.00, 0.00) |

| test | six rules, 24: above | below | seven rules, 28: above | below |
|---|---|---|---|---|
| Jobson-Korkie with Memmel's correction | 6 | 2 | 7 | 2 |
| Ledoit-Wolf HAC | 6 | 1 | 7 | 1 |
| Ledoit-Wolf bootstrap, blocks of 6 | 6 | 1 | 7 | 1 |
| Ledoit-Wolf bootstrap, blocks of 6, Holm | 3 | 0 | 4 | 0 |

## After the paper's sample

| rule | Industry | MKT/SMB/HML | FF-1-factor | FF-4-factor |
|---|---|---|---|---|
| ew | 0.1872 | 0.1089 | 0.1439 | 0.1434 |
| min-c | 0.2037 (0.63, 0.57) | -0.0134 (0.00, 0.00) | 0.1799 (0.13, 0.24) | 0.0393 (0.05, 0.06) |
| lw-min | 0.1887 (0.97, 0.98) | 0.0063 (0.00, 0.00) | 0.2162 (0.07, 0.07) | 0.0502 (0.16, 0.12) |
| lw-min-c | 0.2050 (0.58, 0.52) | 0.0079 (0.00, 0.00) | 0.1789 (0.13, 0.23) | 0.0503 (0.07, 0.08) |

| test | six rules, 24: above | below | seven rules, 28: above | below |
|---|---|---|---|---|
| Jobson-Korkie with Memmel's correction | 2 | 8 | 2 | 9 |
| Ledoit-Wolf HAC | 2 | 8 | 2 | 9 |
| Ledoit-Wolf bootstrap, blocks of 6 | 1 | 5 | 1 | 6 |
| Ledoit-Wolf bootstrap, blocks of 6, Holm | 0 | 5 | 0 | 6 |
