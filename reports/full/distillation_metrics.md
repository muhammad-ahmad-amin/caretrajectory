# Idea 1 — Full (Vitals + Labs) vs. Vitals-Only Distillation

- **Full features**: 533 | **Vitals-only features**: 144 (0 lab columns)
- **Distillation blend**: `y_soft = 0.50 * y_true + 0.50 * p_teacher_platt` (fit on train only)
- **Threshold strategy**: `val:max_utility`

| Model | AUROC | AUPRC | F1 | Utility | Brier | Sens | Spec | FA/pt-day |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Full (Vitals+Labs) | 0.8273 | 0.1003 | 0.1118 | 0.3760 | 0.1310 | 0.6657 | 0.8108 | 3.551 |
| Vitals-Only (Direct) | 0.7509 | 0.0687 | 0.0942 | 0.2393 | 0.1704 | 0.5056 | 0.8296 | 3.641 |
| Vitals-Only (Distilled) | 0.7593 | 0.0700 | 0.0889 | 0.2464 | 0.0174 | 0.5769 | 0.7893 | 4.540 |
