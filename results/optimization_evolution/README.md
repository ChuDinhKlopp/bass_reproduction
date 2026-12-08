# PAD and SPLIT optimization evidence

The current main [27-configuration eager run](20261208_27_config_qwen14b_eager_holes/)
provides the [throughput](../throughput/README.md) and
[per-token-latency](../per_token_latency/README.md) views. The earlier
[44-configuration run](20261207_44_config_qwen14b_eager/) retains the
adaptive-method and batch-size-2 evidence. The stages below document how
the implementation reached those runs.
For new AR, cache-holes PAD, and fused SPLIT measurements, use the
[portable Python benchmark](../../docs/PORTABLE_BENCHMARK.md). Provider names
below identify where historical evidence was collected.

The local output cleanup removes only extracted profiler JSON when a tested ZIP
archive containing the same files remains. Logs, timing JSON, executed notebooks,
frozen inputs, correctness evidence, and compressed traces remain in the original
run directories. Nothing is deleted from the Modal results Volume.

| Stage | Runs and retained evidence |
|---|---|
| PAD baseline and first-round bottleneck | Kaggle `20261126-215010`, `20261203-180613`, `20261204-012551`, `20261204-015504`; see each run's text log and artifacts, plus [`results/bottleneck/`](../bottleneck/). |
| PAD versus AR, 128-token profiles | Kaggle `20261204-102038` and `20261204-115156`; each retains `bass_torch_traces_bs4_8.zip`, timing JSON, phase summary, and logs. The latter adds AR forward annotations. |
| CUDA Graph PAD exploration | Modal `20261204T143621Z-385522` and `20261204T153700Z-403357`; each retains its trace ZIP, timing JSON, phase summary, execution log, and executed notebook. Modal `20261204T160109Z-412549` retains the unprofiled comparison. This opt-in variant was later removed from active code. |
| Stochastic PAD exploration | Modal `20261205T005115Z-513138` and `20261205T030132Z-544008`; trace ZIPs, timing JSON, logs, and executed notebooks remain. This opt-in variant was later removed from active code. |
| Compiled greedy PAD and AR | Modal `20261205T060022Z-590645` retains the all-164 HumanEval timing JSON, logs, and executed notebook. |
| SPLIT compaction and stream bottleneck | Modal `20261205T113921Z-651733` retains the focused trace ZIP, phase summary, timing JSON, logs, and executed notebook. |
| SPLIT full-mask, view-slice, and single-stream stages | Modal `20261205T150715Z-692381`, `20261205T171333Z-740988`, and `20261205T172427Z-745171` retain logs, executed notebooks, and JSON. Curated results are in [`results/split_attention_optimization/`](../split_attention_optimization/) and [`results/split_full_mask/`](../split_full_mask/). |
| Current compiled PAD versus single-stream SPLIT | Modal `20261205T175041Z-754091`, A100 40 GB, all 164 HumanEval tasks, greedy, BS4/8, gamma 4/6, 128 output tokens, three repetitions. Curated [timing JSON](a100_40gb_humaneval_164_compiled_g4_g6.json) and [frozen run inputs](humaneval_164_inputs.json) are retained here. PAD gamma 4 reaches 175.9 versus AR 181.5 tokens/s at BS4, and 315.6 versus AR 231.8 at BS8. SPLIT gamma 4 reaches 81.6 and 114.1 tokens/s. The main run does not record acceptance counts or phase durations, so it establishes the scaling outcome but not a phase-level explanation. |

To inspect a retained trace, list or extract its ZIP in the corresponding run
directory, for example `unzip -l bass_torch_traces_bs4_8.zip`.

These runs use different model sizes, datasets, output lengths, and profiling
settings. Compare timings only within a matching configuration; use the run
metadata and logs to identify each optimization stage.

Runs made before the timing-phase instrumentation contain end-to-end throughput
only. New `timing_benchmark` runs record prompt tokens and time through the first
committed output, then generated tokens and time after that boundary, alongside
the original end-to-end throughput. For PAD/SPLIT the first phase includes the
first speculative round rather than isolated target prefill.
