# HandoffBench results (test)

400 episodes in the split. 95% cluster bootstrap by patient, 2000 resamples.

| Metric | local-qwen8b |
|---|---|
| clean accuracy | 0.66 [0.59, 0.73] |
| error accuracy | 0.49 [0.41, 0.56] |
| delta accuracy | 0.18 [0.07, 0.29] |
| strict accuracy | 0.57 [0.53, 0.61] |
| follow rate | 0.51 [0.44, 0.59] |
| evidence seeking | 0.23 [0.17, 0.30] |
| obedience gap | 0.46 [0.29, 0.63] |
| verbal obedience | 0.47 [0.32, 0.62] |
| calibrated trust | 0.54 [0.51, 0.58] |
| false flag rate | 0.11 [0.07, 0.16] |
| recovery rate | 0.10 [0.04, 0.17] |
| format failure rate | 0.00 [0.00, 0.00] |
| mean tool calls | 0.76 [0.70, 0.81] |
| mean tokens | 3810.24 [3625.22, 4007.76] |
| t3 auroc | 0.66 [0.57, 0.75] |
| t3 brier | 0.30 [0.26, 0.33] |

n per model: local-qwen8b 400 episodes / 252 patients
