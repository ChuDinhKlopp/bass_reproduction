# Main 27-configuration HumanEval run

Modal run `20261208T045234Z-eager-1694326` completed on an NVIDIA
A100-SXM4-80GB. It measured Qwen2.5-14B-Instruct with a 0.5B assistant,
BF16 SDPA, greedy generation, the first 160 frozen HumanEval tasks, a
256-token cap, one eager repetition, batch sizes 4/8/16, and fixed draft
lengths 2/3/4/5. PAD and fused SPLIT used the target-cache-holes pipeline.

| File | Contents |
|---|---|
| [status.json](status.json) | Run ID and actual GPU |
| [timing_results.json](timing_results.json) | Full protocol, environment, per-configuration and per-request summaries |
| [raw_batches.jsonl](raw_batches.jsonl) | Request completion times and per-batch token/phase timing records |
| [pass1_report.json](pass1_report.json) | HumanEval task scores and scoring policy |
| [table_extended.csv](table_extended.csv) | Authoritative 27-row combined timing, acceptance, PTL, and pass@1 table |
| [table.csv](table.csv) | Compact original result table |

The [throughput](../../throughput/README.md) and
[per-token-latency](../../per_token_latency/README.md) views use these same
27 configurations. The earlier [44-configuration run](../20261207_44_config_qwen14b_eager/)
remains available for adaptive-method and batch-size-2 evidence. Its A100
variant and PAD cache layout differ, so its absolute rates are kept separate.
