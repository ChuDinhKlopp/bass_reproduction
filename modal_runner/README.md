# BASS notebook on Modal A100

This directory requests one A100 80GB for every Modal notebook run.
The runner records the actual GPU model and requires approximately 80 GB.
It uses the repository's
`uv.lock` and saves the executed notebook, streamed text log, JSON results, and
other `/kaggle/working` artifacts to a persistent Modal Volume. The original
notebook is not edited. The runner changes the experiment selector and compile
setting in a private execution copy for each run.

From the repository root:

```bash
./modal_runner/run.sh
```

The default mode is `compiled`, which applies `torch.compile` with
`mode="default"` to both model forwards. Use `--mode eager` for an uncompiled
comparison. The current notebook selects the first 160 HumanEval tasks,
batch sizes 2/4/8/16, fixed draft lengths 2/3/4/5 plus adaptive PAD and fused
SPLIT, greedy generation, and one timed repetition. The scorer writes the
seven-column timing and pass@1 CSV after generation.

Resume the interrupted 44-configuration eager HumanEval run from its saved
batch records and completion files:

```bash
./modal_runner/run.sh --mode eager --resume-run 20261207T132021Z-eager-1429638
```

The runner verifies the model, input hash, settings, task order, and generated
token counts before reusing each complete configuration. It reuses the 31
complete configurations from that run, restarts the partially measured BS8
adaptive PAD configuration, and measures the remaining configurations. The
new run copies reused completions into its own artifact directory so the
normal HumanEval scorer can produce the final CSV. If Modal preempts the new
run, its next attempt resumes from the saved results in that run. Earlier
attempts remain under `attempts/` in the Volume. Each configuration records
its GPU model in the timing JSON. For resumed runs, the runner requires the
same reported GPU name and memory before notebook execution. The interrupted
run used `NVIDIA A100 80GB PCIe` (85,123,137,536 bytes); if Modal assigns an
SXM4 variant, the resume exits before timing and leaves the saved results
untouched. Modal's `A100-80GB` selector does not distinguish PCIe from SXM4.
The resume also pins the target and assistant to the original Hugging Face
commit IDs recorded in that run's local `submit.log`. Keep that log available
when issuing `--resume-run`. The timing recovery checks the original and new
PyTorch/Transformers versions, model IDs, dtypes, attention backends, seed,
input hash, and experiment settings before reusing measured configurations.
Reused configurations recover throughput, phase timing, per-token latency,
acceptance summaries, and completions from the saved raw
records. Their peak-memory values and adaptive per-round gamma histories are
unavailable because the interrupted run did not checkpoint those fields.

To compare compiled and eager inference on two independent A100 jobs, prefetch
the models once, then start these commands in **two terminals** without waiting
for the first benchmark to finish:

```bash
uvx --from modal==1.7.0 modal run modal_runner/app.py --prefetch-only
```

Terminal 1:

```bash
./modal_runner/run.sh --experiment timing_benchmark,humaneval_pass1 --mode compiled --skip-prefetch
```

Terminal 2:

```bash
./modal_runner/run.sh --experiment timing_benchmark,humaneval_pass1 --mode eager --skip-prefetch
```

`--mode compile` is an alias for `--mode compiled`. Both invocations request a
separate A100 80GB function and receive distinct run IDs and output folders.
The private notebook copies differ only in `BASS_TIMING_COMPILE_FORWARDS` and
their mode-specific result labels; the workload and seven-column report format
are identical. `--skip-prefetch` avoids two simultaneous writes to the shared
model cache. Modal may queue a job if the account cannot run two A100 functions
at once. Check `status.json` for the actual GPU before comparing performance.

The runner first downloads the notebook's target and assistant models in a
CPU-only Modal function, committing each completed file to the shared HF cache.
Only after that function succeeds does it start the A100 notebook. To populate
the cache without starting a GPU run:

```bash
uvx --from modal==1.7.0 modal run modal_runner/app.py --prefetch-only
```

The CPU prefetch prints each filename before and after download. It uses the
Hub's regular HTTP transport and times out after 60 seconds of inactivity.
A failed download stops the command before any A100 is allocated.

Pass a comma-separated selector list to run other experiments, for example:

```bash
./modal_runner/run.sh correctness_bs1,correctness_bs4
```

To compare the opt-in SPLIT attention ablations on frozen CNN/DailyMail batches:

```bash
./modal_runner/run.sh split_attention_ablations
```

The experiment checks attention values and 32-token generated sequences, then
records BS4/BS8 similar and mixed attention and end-to-end timings in
`bass_split_attention_ablations.json`. It leaves the default SPLIT path unchanged.

To check the opt-in fused ragged-attention path against the current SPLIT path
on an A100, run:

```bash
./modal_runner/run.sh split_fused_ragged_validation --mode eager
```

This checks BF16 masked GQA values for similar and mixed K/V lengths, the
per-request causal-offset oracle, and 24-token BS4/BS8 generation. It measures
both GPU attention time and short end-to-end generation time. The downloaded
`bass_split_fused_ragged_validation.json` records errors, timings, and exact
sequence matches, including the first differing token and surrounding text
when a row diverges. The kernel is selected only inside the validation experiment;
ordinary SPLIT remains the default. Both the attention microbenchmark and short
generation timing warm each path before measuring, so first-use Triton
compilation is excluded.

To profile current SPLIT and fused SPLIT on identical HumanEval batches:

```bash
./modal_runner/run.sh split_fused_profile --mode eager
```

The focused run uses Qwen2.5-14B/0.5B, the frozen HumanEval prompts, BF16,
greedy decoding, draft length 4, batches of 4 and 8, and 32 new tokens. It
warms each variant, records unprofiled elapsed time, and saves separate
PyTorch traces in `bass_split_fused_profile_traces.zip`. The companion
`bass_split_fused_profile_phases.json` records per-stage CPU spans, GPU kernel
time, launch counts, and the most expensive kernel names. The unprofiled
comparisons and any token differences are in
`bass_split_fused_profile_report.json`. Profiled elapsed time includes
profiler overhead and must not be used for throughput comparisons.

To inspect the first full-mask versus compacted SPLIT token differences:

```bash
./modal_runner/run.sh split_full_mask_mismatch
```

This two-pass experiment saves `bass_split_full_mask_mismatch.json`.

The current notebook selects `timing_benchmark,humaneval_pass1` for an
unprofiled greedy comparison of target-only AR, ordinary PAD, and SPLIT. It uses
Qwen2.5-14B-Instruct as target, Qwen2.5-0.5B-Instruct as assistant, fixed
draft lengths 2, 3, and 5, and the first 160 prompts from the 164-task frozen HumanEval file
for every method. It runs complete batches of 4, 8, and 16, up to 256 new tokens,
and one repetition. Both model
bodies use `torch.compile` in default mode. Manual CUDA Graph replay is
disabled; PAD/SPLIT acceptance-length logging is
enabled. Models use BF16 with SDPA. The run
saves timing JSON, generated text, subset pass@1 results for all three methods, and
`bass_humaneval_first160_fixed_timing_greedy.csv`. This pass@1 is over the
selected 160 official tasks, not the full 164-task HumanEval score. The CSV has columns `methods`,
`batch size`, `e2e throughput`, `first round throughput`,
`after first round throughput`, `acceptance length`, and `pass@1`. The companion
`bass_humaneval_first160_fixed_timing_greedy_extended.csv` also contains AR
speedup ratios and mean per-token latency (First, Last, All, in ms/token).
PAD and SPLIT method labels include `gamma=2`, `gamma=3`, or `gamma=5` to
distinguish rows while keeping the seven requested primary columns. The
acceptance-length cells contain the mean accepted draft tokens per active
request-round for PAD and SPLIT, pooled across repetitions; AR has no draft
acceptance length. Acceptance collection records tensors during PAD/SPLIT
rounds, so compare these throughputs with runs using the same logging setting.
The CSV has one
row per method, draft length, and batch size, with median throughput and mean pass@1 across
the configured repetitions. First-round throughput counts generated tokens committed in the
first AR step or PAD round divided by time to that commit. Later throughput
counts subsequent generated tokens divided by the remaining decode time.
Per-token latency divides each request's completion time from batch start by
its own generated-token count. First and Last select requests by completion
time within each input batch, then average those values over batches; All
averages the per-request values. The append-only
`*_timing_results.raw_batches.jsonl` file records every measured batch with its
source IDs, per-request token counts and completion times, phase times, and
protocol metadata. Each record is written after its measured batch finishes.
Previously saved runs lack individual completion times and cannot recover these values.
For PAD, the first-round boundary includes drafting and verification; it is
not isolated target-only prefill. The result JSON also stores phase durations
and token counts.

After downloading a run, rebuild its timing table locally from the raw file:

```bash
python -m experiments.timing.aggregate_raw_timing modal_runner/output/<run-id>/<run-id>
```

This writes `bass_recomputed_timing.csv` beside the raw file. Its columns are
Batch, AR/PAD E2E, AR/PAD first round, AR/PAD later, and First/Last/All mean
per-token latency. PAD throughput cells include the ratio to AR; latency cells
show both methods and the AR/PAD latency ratio. The command also writes
`bass_recomputed_timing.md` and a numeric
`bass_recomputed_timing_by_method.csv`, which includes pass@1 if the downloaded
score report is present. All timing values are recalculated from the batch
records. For an interrupted run, add `--allow-partial` to inspect its completed
batches. The notebook still writes its own summary for convenience.
For a run that includes SPLIT, use the numeric `*_by_method.csv` to compare all
three methods; the paired comparison file is an AR/PAD presentation table.

To rerun the previous XSum/HumanEval trace selector, use:

```bash
./modal_runner/run.sh two_dataset_trace
```

The run reuses `experiments/inputs/frozen_humaneval_all164_7b.json`; the notebook
checks that the Qwen target and assistant tokenizers match before generation.

The command streams cell output and downloads the run to
`modal_runner/output/<run-id>/`. Each run also remains in the
`bass-modal-notebook-results` Modal Volume under `runs/<run-id>/`. If the local
download is interrupted, use the `modal volume get` command printed by the
runner. `execution.log`, `executed.ipynb`, and `status.json` are saved even when
a notebook cell fails.

Modal authentication and a valid payment method are required for an A100.
The runner requests `A100-80GB` and 64 GiB of container RAM for model loading.
The runtime check requires an A100 with at least 72 GiB of GPU memory.
The first run installs the pinned dependencies; model files are downloaded by
the CPU prefetch and reused from the `bass-modal-hf-cache` Volume. The function is limited
to 12 hours. The notebook loads Qwen2.5-14B-Instruct and Qwen2.5-0.5B-Instruct on GPU 0.
