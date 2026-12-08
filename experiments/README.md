# Experiments

Run commands from the repository root. The notebook is the entry point for GPU
experiments; `--experiment` selects its named cells. Modal runs the configured
Qwen2.5-14B/0.5B A100 profile. The Kaggle builder selects the 3B/T4 profile.

| Suite | Purpose |
| --- | --- |
| [inputs](inputs/README.md) | Freeze, hash, and embed benchmark prompts |
| [pad_correctness](pad_correctness/README.md) | PAD acceptance, cache, EOS, and output checks |
| [split_correctness](split_correctness/README.md) | SPLIT isolation, cache, attention, and 32-prompt checks |
| [adaptive](adaptive/README.md) | Adaptive draft-length transitions and comparison |
| [split_attention](split_attention/README.md) | Attention variants, ablations, and oracles |
| [timing](timing/README.md) | End-to-end timing, HumanEval scoring, and tables |
| [profiling](profiling/README.md) | PyTorch traces and phase attribution |
| [cuda_graph](cuda_graph/README.md) | Manual graph replay correctness |
| [common](common/README.md) | Shared test helpers and dual-GPU worker |
| [runners](runners/README.md) | Kaggle submission builders |

The notebook creates these package directories before any `%%writefile` cell.
Its embedded source for each written module matches the file in this tree.
Curated historical outputs remain under [`results/`](../results/); downloaded
Kaggle and Modal output directories remain ignored by Git.

```bash
./modal_runner/run.sh --experiment timing_benchmark,humaneval_pass1 --mode eager
./run_nb_on_kaggle.sh --model qwen2.5-3b
```
