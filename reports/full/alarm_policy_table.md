# Idea 3 — Calibration, Utility Thresholding & False-Alarm Policy Results

All calibrators, thresholds, and operating points are fit strictly on `val` and evaluated unchanged on `test`.

## Calibration × Threshold Comparison (Raw Hourly Alarms, `k=1`)

| Model | Calibration | Brier (test) | ECE (test) | Utility (F1) | Utility (MaxUtil) | Utility (90% Sens) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| lightgbm | uncalibrated | 0.1262 | 0.2517 | 0.2372 | 0.3738 | 0.1764 |
| lightgbm | platt | 0.0170 | 0.0010 | 0.2372 | 0.3737 | 0.1764 |
| lightgbm | isotonic | 0.0170 | 0.0008 | 0.2372 | 0.3748 | 0.1043 |
| logistic_regression | uncalibrated | 0.1853 | 0.3464 | 0.1886 | 0.301 | -0.0615 |
| logistic_regression | platt | 0.0173 | 0.0009 | 0.1886 | 0.301 | -0.0615 |
| logistic_regression | isotonic | 0.0173 | 0.0006 | 0.1886 | 0.3005 | -0.0834 |
| teacher_full | uncalibrated | 0.1310 | 0.2804 | 0.269 | 0.376 | 0.2074 |
| teacher_full | platt | 0.0170 | 0.0010 | 0.269 | 0.3728 | 0.2074 |
| teacher_full | isotonic | 0.0170 | 0.0008 | 0.269 | 0.3764 | 0.2027 |
| vitals_direct | uncalibrated | 0.1704 | 0.3557 | 0.1245 | 0.2393 | -0.069 |
| vitals_direct | platt | 0.0174 | 0.0009 | 0.1245 | 0.2393 | -0.069 |
| vitals_direct | isotonic | 0.0174 | 0.0008 | 0.1245 | 0.2409 | -0.077 |
| vitals_distilled | uncalibrated | 0.0174 | 0.0010 | 0.1434 | 0.2464 | -0.0368 |
| vitals_distilled | platt | 0.0174 | 0.0025 | 0.1434 | 0.2464 | -0.0368 |
| vitals_distilled | isotonic | 0.0174 | 0.0008 | 0.1434 | 0.2453 | -0.0374 |
| xgboost | uncalibrated | 0.1310 | 0.2804 | 0.269 | 0.376 | 0.2074 |
| xgboost | platt | 0.0170 | 0.0010 | 0.269 | 0.3728 | 0.2074 |
| xgboost | isotonic | 0.0170 | 0.0008 | 0.269 | 0.3764 | 0.2027 |

## Bedside Alarm Policy Sweep — `teacher_full` (`isotonic`)

| k (persist) | Cooldown (h) | Utility | Pt. Sens | Caught ≥6h | Median Lead (IQR) | FA events/pt-day |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0 | 0.3764 | 0.8662 | 83.0% | 30.5h (9.0–76.0) | 3.561 |
| 1 | 3 | 0.3764 | 0.8662 | 83.0% | 30.5h (9.0–76.0) | 1.367 |
| 1 | 6 | 0.3764 | 0.8662 | 83.0% | 30.5h (9.0–76.0) | 0.797 |
| 1 | 12 | 0.3764 | 0.8662 | 83.0% | 30.5h (9.0–76.0) | 0.504 |
| 2 | 0 | 0.3711 | 0.8254 | 79.4% | 29.5h (9.0–75.0) | 3.068 |
| 2 | 3 | 0.3711 | 0.8254 | 79.4% | 29.5h (9.0–75.0) | 1.155 |
| 2 | 6 | 0.3711 | 0.8254 | 79.4% | 29.5h (9.0–75.0) | 0.669 |
| 2 | 12 | 0.3711 | 0.8254 | 79.4% | 29.5h (9.0–75.0) | 0.427 |
| 3 | 0 | 0.3590 | 0.7914 | 79.9% | 29.0h (9.0–75.0) | 2.715 |
| 3 | 3 | 0.3590 | 0.7914 | 79.9% | 29.0h (9.0–75.0) | 1.018 |
| 3 | 6 | 0.3590 | 0.7914 | 79.9% | 29.0h (9.0–75.0) | 0.589 |
| 3 | 12 | 0.3590 | 0.7914 | 79.9% | 29.0h (9.0–75.0) | 0.378 |
| 4 | 0 | 0.3443 | 0.7483 | 82.1% | 29.0h (9.0–75.5) | 2.424 |
| 4 | 3 | 0.3443 | 0.7483 | 82.1% | 29.0h (9.0–75.5) | 0.894 |
| 4 | 6 | 0.3443 | 0.7483 | 82.1% | 29.0h (9.0–75.5) | 0.525 |
| 4 | 12 | 0.3443 | 0.7483 | 82.1% | 29.0h (9.0–75.5) | 0.339 |
