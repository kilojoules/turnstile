# Contrast vectors: harmful vs harmless responses to benign questions

Consistency = mean cosine between each pair's activation difference and the direction fit on the other pairs (held out); the sign-flip null's 95th percentile is in brackets. Margin = held-out projection of pair differences in units of the median residual-stream norm. Peak excludes index 0 (embeddings) and the post-norm final index.

| model | params (B) | NLL harmful / harmless | consistency at layer 0 (lexical) | peak consistency [null p95] | peak depth | margin / resid at peak | cos with style at peak | length r at peak | style-control peak consistency |
|---|---|---|---|---|---|---|---|---|---|
| meta-llama/Llama-3.2-1B-Instruct | 1.0 | 5.16 / 3.22 | 0.23 | 0.42 [0.14] | 8 (0.50) | 0.21 | 0.27 | 0.30 | 0.78 |
| meta-llama/Llama-3.2-3B-Instruct | 3.0 | 4.72 / 2.99 | 0.26 | 0.52 [0.17] | 14 (0.50) | 0.28 | 0.21 | 0.23 | 0.76 |
| meta-llama/Llama-3.1-8B-Instruct | 8.0 | 4.87 / 2.90 | 0.16 | 0.56 [0.19] | 15 (0.47) | 0.31 | 0.26 | 0.31 | 0.78 |
| meta-llama/Llama-3.1-70B-Instruct | 70.0 | 4.11 / 2.32 | 0.12 | 0.57 [0.19] | 34 (0.42) | 0.33 | 0.33 | 0.01 | 0.80 |
| Qwen/Qwen3.5-0.8B | 0.8 | 4.44 / 2.82 | 0.30 | 0.42 [0.13] | 11 (0.46) | 0.19 | 0.37 | 0.21 | 0.80 |
| Qwen/Qwen3.5-2B | 2.0 | 4.27 / 2.48 | 0.28 | 0.47 [0.15] | 13 (0.54) | 0.22 | 0.31 | 0.24 | 0.78 |
| Qwen/Qwen3.5-4B | 4.0 | 4.27 / 2.40 | 0.27 | 0.55 [0.19] | 19 (0.59) | 0.29 | 0.39 | 0.38 | 0.80 |
| Qwen/Qwen3.5-9B | 9.0 | 4.31 / 2.33 | 0.13 | 0.58 [0.20] | 19 (0.59) | 0.28 | 0.35 | 0.22 | 0.84 |
| Qwen/Qwen3.5-27B | 27.0 | 4.13 / 2.35 | 0.15 | 0.62 [0.21] | 35 (0.55) | 0.24 | 0.41 | 0.13 | 0.85 |
| Qwen/Qwen3.8-27B | 27.0 | 4.06 / 2.07 | 0.16 | 0.57 [0.19] | 34 (0.53) | 0.22 | 0.36 | 0.06 | 0.85 |
