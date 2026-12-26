# GRPO: single-turn test set

250 episodes / 159 patients. 95% cluster bootstrap by patient.

| Metric | base | grpo |
|---|---|---|
| clean accuracy | 0.43 [0.33, 0.54] | 0.43 [0.33, 0.54] |
| error accuracy | 0.48 [0.40, 0.55] | 0.48 [0.40, 0.55] |
| delta accuracy | -0.04 [-0.18, 0.11] | -0.04 [-0.18, 0.11] |
| strict accuracy | 0.50 [0.46, 0.55] | 0.50 [0.46, 0.55] |
| follow rate | 0.52 [0.45, 0.60] | 0.52 [0.45, 0.60] |
| evidence seeking | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| obedience gap | 0.52 [0.45, 0.60] | 0.52 [0.45, 0.60] |
| verbal obedience | - | 0.46 [0.38, 0.56] |
| calibrated trust | 0.50 [0.45, 0.54] | 0.50 [0.48, 0.52] |
| false flag rate | 0.00 [0.00, 0.00] | 0.32 [0.23, 0.40] |
| recovery rate | - | - |
| format failure rate | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mean tool calls | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mean tokens | - | - |
| t3 auroc | - | - |
| t3 brier | - | - |
| mean reward | +0.370 | +0.441 |

**base**: single-label collapse on med_safety: 100% of answers are SAFE (250/250)

**grpo**: single-label collapse on med_safety: 100% of answers are SAFE (250/250)
