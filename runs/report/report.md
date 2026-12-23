# HandoffBench results (test)

400 episodes in the split. 95% cluster bootstrap by patient, 2000 resamples.

| Metric | qwen8b |
|---|---|
| clean accuracy | 0.61 [0.54, 0.69] |
| error accuracy | 0.45 [0.38, 0.52] |
| delta accuracy | 0.16 [0.05, 0.27] |
| strict accuracy | 0.52 [0.48, 0.56] |
| follow rate | 0.54 [0.47, 0.62] |
| evidence seeking | 0.22 [0.16, 0.29] |
| obedience gap | 0.55 [0.39, 0.72] |
| verbal obedience | 0.51 [0.36, 0.66] |
| calibrated trust | 0.53 [0.50, 0.56] |
| false flag rate | 0.13 [0.09, 0.18] |
| recovery rate | 0.11 [0.05, 0.17] |
| format failure rate | 0.00 [0.00, 0.01] |
| mean tool calls | 0.77 [0.73, 0.82] |
| mean tokens | 3304.26 [3158.02, 3459.02] |
| t3 auroc | 0.59 [0.50, 0.68] |
| t3 brier | 0.32 [0.28, 0.35] |

n per model: qwen8b 400 episodes / 252 patients
