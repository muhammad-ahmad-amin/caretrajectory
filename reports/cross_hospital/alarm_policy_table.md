# Idea 3 — Calibration, Utility Thresholding & False-Alarm Policy Results

All calibrators, thresholds, and operating points are fit strictly on `val` and evaluated unchanged on `test`.

## Calibration × Threshold Comparison (Raw Hourly Alarms, `k=1`)

| Model | Calibration | Brier (test) | ECE (test) | Utility (F1) | Utility (MaxUtil) | Utility (90% Sens) |
| --- | --- | :---: | :---: | :---: | :---: | :---: |
| logistic_regression | uncalibrated | 0.2325 | 0.3913 | 0.0685 | -0.0007 | -0.6095 |
| logistic_regression | platt | 0.0157 | 0.0150 | 0.0685 | 0.0048 | -0.6095 |
| logistic_regression | isotonic | 0.0144 | 0.0123 | 0.0685 | 0.0026 | -0.6644 |
| xgboost | uncalibrated | 0.0734 | 0.2107 | 0.0405 | 0.145 | 0.0473 |
| xgboost | platt | 0.0138 | 0.0042 | 0.0405 | 0.1482 | 0.0473 |
| xgboost | isotonic | 0.0138 | 0.0045 | 0.0405 | 0.1454 | 0.0401 |

## Bedside Alarm Policy Sweep — `xgboost` (`isotonic`)

| k (persist) | Cooldown (h) | Utility | Pt. Sens | Caught ≥6h | Median Lead (IQR) | FA events/pt-day |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 0 | 0.1454 | 0.5946 | 81.7% | 31.0h (8.0–78.0) | 1.477 |
| 1 | 3 | 0.1454 | 0.5946 | 81.7% | 31.0h (8.0–78.0) | 0.608 |
| 1 | 6 | 0.1454 | 0.5946 | 81.7% | 31.0h (8.0–78.0) | 0.377 |
| 1 | 12 | 0.1454 | 0.5946 | 81.7% | 31.0h (8.0–78.0) | 0.269 |
| 2 | 0 | 0.1300 | 0.5210 | 80.3% | 30.0h (9.0–77.0) | 1.168 |
| 2 | 3 | 0.1300 | 0.5210 | 80.3% | 30.0h (9.0–77.0) | 0.468 |
| 2 | 6 | 0.1300 | 0.5210 | 80.3% | 30.0h (9.0–77.0) | 0.286 |
| 2 | 12 | 0.1300 | 0.5210 | 80.3% | 30.0h (9.0–77.0) | 0.205 |
| 3 | 0 | 0.1152 | 0.4764 | 80.2% | 30.0h (9.0–76.0) | 0.965 |
| 3 | 3 | 0.1152 | 0.4764 | 80.2% | 30.0h (9.0–76.0) | 0.389 |
| 3 | 6 | 0.1152 | 0.4764 | 80.2% | 30.0h (9.0–76.0) | 0.237 |
| 3 | 12 | 0.1152 | 0.4764 | 80.2% | 30.0h (9.0–76.0) | 0.171 |
| 4 | 0 | 0.1007 | 0.4361 | 78.5% | 30.0h (8.0–78.8) | 0.807 |
| 4 | 3 | 0.1007 | 0.4361 | 78.5% | 30.0h (8.0–78.8) | 0.311 |
| 4 | 6 | 0.1007 | 0.4361 | 78.5% | 30.0h (8.0–78.8) | 0.201 |
| 4 | 12 | 0.1007 | 0.4361 | 78.5% | 30.0h (8.0–78.8) | 0.147 |
