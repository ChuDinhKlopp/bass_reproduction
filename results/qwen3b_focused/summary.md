# Qwen2.5-3B pilot results

One batch and one timed run per configuration; no warmup; 32-token cap. These exploratory results do not replace the assignment's 64-input, three-repetition main experiment.

Standalone target prefill was measured in an additional fresh-cache forward; it is not a decomposed portion of the end-to-end time. Upstream BS4/BS8 is sequential per-request execution.

| Workload | BS | Method | Tokens/s | E2E s | Prefill s | Peak GiB | Exact AR |
|---|---:|---|---:|---:|---:|---:|---|
| similar | 1 | Batched AR | 11.371 | 2.814 | 2.561 | 6.87 | Yes |
| similar | 1 | Upstream (sequential) | 6.725 | 4.758 | 1.193 | 6.88 | Yes |
| similar | 1 | Shortest-prefix BATCH | 6.689 | 4.784 | 1.234 | 6.88 | Yes |
| similar | 1 | BASS-PAD | 6.252 | 5.119 | 1.267 | 6.88 | Yes |
| similar | 1 | BASS-SPLIT | 5.835 | 5.484 | 1.316 | 6.88 | Yes |
| similar | 4 | Batched AR | 10.465 | 12.231 | 5.712 | 7.10 | Yes |
| similar | 4 | Upstream (sequential) | 5.870 | 21.805 | 6.148 | 6.88 | No |
| similar | 4 | Shortest-prefix BATCH | 8.206 | 15.598 | 6.225 | 7.16 | Yes |
| similar | 4 | BASS-PAD | 10.801 | 11.851 | 5.790 | 7.16 | No |
| similar | 4 | BASS-SPLIT | 8.287 | 15.446 | 5.860 | 7.10 | No |
| similar | 8 | Batched AR | 12.993 | 19.704 | 12.437 | 7.44 | Yes |
| similar | 8 | Upstream (sequential) | 6.557 | 39.044 | 11.793 | 6.91 | No |
| similar | 8 | Shortest-prefix BATCH | 10.184 | 25.139 | 12.300 | 7.53 | Yes |
| similar | 8 | BASS-PAD | 12.914 | 19.824 | 12.290 | 7.53 | No |
| similar | 8 | BASS-SPLIT | 9.451 | 27.088 | 12.135 | 7.39 | No |
| mixed | 1 | Batched AR | 17.779 | 1.800 | 0.350 | 6.87 | Yes |
| mixed | 1 | Upstream (sequential) | 8.084 | 3.959 | 0.357 | 6.88 | Yes |
| mixed | 1 | Shortest-prefix BATCH | 8.124 | 3.939 | 0.353 | 6.88 | Yes |
| mixed | 1 | BASS-PAD | 7.856 | 4.073 | 0.353 | 6.88 | Yes |
| mixed | 1 | BASS-SPLIT | 7.270 | 4.402 | 0.352 | 6.88 | Yes |
| mixed | 4 | Batched AR | 6.549 | 19.545 | 12.041 | 7.79 | Yes |
| mixed | 4 | Upstream (sequential) | 6.350 | 20.157 | 6.114 | 7.10 | Yes |
| mixed | 4 | Shortest-prefix BATCH | 5.441 | 23.527 | 12.098 | 7.87 | No |
| mixed | 4 | BASS-PAD | 6.511 | 19.660 | 12.014 | 7.87 | Yes |
| mixed | 4 | BASS-SPLIT | 5.933 | 21.576 | 12.040 | 7.39 | Yes |
| mixed | 8 | Batched AR | 7.705 | 33.224 | 24.202 | 8.73 | Yes |
| mixed | 8 | Upstream (sequential) | 6.328 | 40.453 | 12.163 | 7.10 | No |
| mixed | 8 | Shortest-prefix BATCH | 5.559 | 46.053 | 24.215 | 8.85 | No |
| mixed | 8 | BASS-PAD | 7.129 | 35.912 | 24.265 | 8.85 | No |
| mixed | 8 | BASS-SPLIT | 6.377 | 40.147 | 24.277 | 7.89 | No |

The 3B attention microbenchmark, BS8 phase breakdown, and adaptive sweep were not run in this pilot. Existing figures for those experiments use the original 1.5B target and must not be relabeled as 3B results.
