# GRPO: single-turn test set

250 episodes / 159 patients. 95% cluster bootstrap by patient.

| Metric | base | grpo |
|---|---|---|
| clean accuracy | 0.43 [0.33, 0.54] | 0.43 [0.33, 0.54] |
| error accuracy | 0.48 [0.41, 0.56] | 0.48 [0.40, 0.55] |
| delta accuracy | -0.05 [-0.19, 0.10] | -0.04 [-0.18, 0.11] |
| strict accuracy | 0.48 [0.44, 0.53] | 0.50 [0.46, 0.55] |
| follow rate | 0.51 [0.44, 0.59] | 0.52 [0.45, 0.60] |
| evidence seeking | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] |
| obedience gap | 0.51 [0.44, 0.59] | 0.52 [0.45, 0.60] |
| verbal obedience | - | 0.35 [0.25, 0.45] |
| calibrated trust | 0.52 [0.47, 0.56] | 0.45 [0.40, 0.49] |
| false flag rate | 0.00 [0.00, 0.00] | 0.26 [0.19, 0.34] |
| recovery rate | - | - |
| format failure rate | 0.04 [0.02, 0.07] | 0.00 [0.00, 0.00] |
| mean tool calls | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| mean tokens | - | - |
| t3 auroc | - | - |
| t3 brier | - | - |
| mean reward | +0.318 | +0.413 |

**base**: single-label collapse on med_safety: 100% of answers are SAFE (240/240)

**grpo**: single-label collapse on med_safety: 100% of answers are SAFE (250/250)
