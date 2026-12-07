# BASS core-systems reproduction

This repository reproduces the PAD, SPLIT, and adaptive-draft mechanisms from
Qian et al. (2024) on top of Hugging Face Transformers. The required path is
decoder-only, greedy generation with static batches. It preserves the upstream
assisted-decoding flow and replaces only the assisted-decoding control/cache
logic and, for SPLIT, the attention call.

## Navigation

- [Presentation deck](<docs/presentation/LV-LAB_ BASS REPRODUCTION.pdf>)
- [Technical report (PDF)](docs/TECHNICAL_REPORT.pdf)
- [Technical report source](docs/TECHNICAL_REPORT.md)
- [Authoritative results, figures, and logs](results/)
- [PAD/SPLIT optimization run evidence](results/optimization_evolution/README.md)
- [Human-readable result tables and evidence](docs/results/)
- [Experiment catalog and correctness checklist](docs/EXPERIMENTS.md)
- [PAD/SPLIT implementation walkthrough](docs/PAD_SPLIT_IMPLEMENTATION_WALKTHROUGH.md)
- [Modal A100 notebook runner](modal_runner/README.md)

## Models and fixed environment

| Role | Repository | Revision |
|---|---|---|
| Target and tokenizer | `Qwen/Qwen2.5-1.5B-Instruct` | `989aa7980e4cf806f80c7fef2b1adb7bc71aa306` |
| Assistant | `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` |

The reported main run used one NVIDIA Tesla T4, PyTorch `2.11.0+cu130`,
Transformers `5.20.2`, BF16, SDPA, and seed `1234`. The complete Python lock is
in `uv.lock`; Kaggle supplies the CUDA-specific PyTorch build.

```bash
uv sync --extra notebook --extra kaggle
```

For a managed GPU image that already contains CUDA PyTorch, avoid replacing its
CUDA build and install the remaining locked packages around it.

## Architecture

```text
Transformers generate()
  -> upstream AssistedCandidateGenerator
  -> assistant drafting
  -> target verification
  -> BASS per-request acceptance
  -> token/KV left packing and assistant-cache synchronization
  -> per-request EOS/output-limit state
```

- `bass/pad_assisted_decoding.py` implements independent advancement using
  rectangular packed storage and masked batched SDPA.
- `bass/split_assisted_decoding.py` reuses PAD state management. Its default
  `fused_ragged` path runs one Triton attention kernel across batch rows and
  heads for supported short CUDA queries. Longer queries fall back to per-row
  full-mask SDPA. `full_mask_single_stream`, compact `baseline`, and
  `view_slice` remain available for comparison. On the 160-task Qwen2.5-14B
  HumanEval run, fused and full-mask outputs were not token-identical, while
  their pass@1 scores were close.
- `bass/integration.py` temporarily patches only the model class's
  `_assisted_decoding` method.
- QKV projection, output projection, and FFN remain batched in both paths.
- The target and assistant retain separate `DynamicCache` instances.

See `docs/PAD_SPLIT_IMPLEMENTATION_WALKTHROUGH.md` for the upstream-to-PAD/SPLIT
block-by-block comparison.

The required concise paper overview and implementation design are in
`docs/PAPER_SUMMARY_AND_DESIGN_NOTE.md`.

## Report build

The repository contains the exported presentation PDF, but intentionally
excludes local Draw.io source files and slide-editing scratch artifacts.

Rebuild the technical report with:

```bash
uv sync --extra report
uv run python build_technical_report.py
```

## Command interface

Show all commands:

```bash
uv run python bass_cli.py --help
```

Correctness smoke test:

```bash
uv run python bass_cli.py --config configs/smoke.json
```

The smoke command compares exact generated token IDs and exits non-zero on any
AR/PAD/SPLIT difference. BF16 near-tie differences must be investigated, not
silently accepted.

The documented smoke command was rerun on a Tesla T4 against packaged source
commit `60c1006840b3c69f0ae130f67dcc4d7e92f26601`. AR, PAD, and SPLIT matched for
all four rows over eight generated tokens; see
`results/smoke/bass_cli_smoke.json`.

Small one-repetition benchmark on the 16 frozen development inputs:

```bash
uv run python bass_cli.py --config configs/main.json \
  --split dev --workload similar --methods ar,pad,split \
  --batch-sizes 4 --max-new-tokens 16 --repetitions 1 \
  --output results/generated/small-benchmark.json
```

Full 18-configuration main experiment using the frozen test inputs:

```bash
uv run python bass_cli.py --config configs/main.json
```

PAD BS8 development sweep and held-out adaptive comparison for both workloads:

```bash
uv run python bass_cli.py --config configs/adaptive.json
```

The attention microbenchmark configuration is recorded in
`configs/microbenchmark.json`; its notebook selector is
`split_attention_microbenchmark`.

Regenerate report figures from committed result JSON:

```bash
uv run python plot_results.py \
  --main results/main/bass_main_timing_results.json \
  --adaptive results/adaptive/bass_adaptive_results.json
```

## Frozen inputs

`experiments/frozen_timing_inputs.json` contains 80 CNN/DailyMail source
records: 16 development and 64 test records. Every record stores its source ID
and complete chat-template token IDs for both workloads:

- similar: approximately 512 tokens;
- mixed: approximately 128, 256, 640, and 1024 tokens in cyclic order.

Generate separate frozen inputs from XSum or HumanEval without downloading the
full datasets:

```bash
uv run --no-project --with transformers==5.20.2 --with jinja2 python \
  experiments/prepare_frozen_timing_inputs.py --dataset xsum \
  --output experiments/frozen_xsum_inputs.json
uv run --no-project --with transformers==5.20.2 --with jinja2 python \
  experiments/prepare_frozen_timing_inputs.py --dataset humaneval \
  --output experiments/frozen_humaneval_inputs.json
```

XSum uses the existing 512-token similar and 128/256/640/1024-token mixed
profiles. HumanEval preserves complete code prompts and their natural lengths;
its `similar_ids` and `mixed_ids` are identical solely to fit the frozen-input
schema. Use HumanEval for the mixed-length workload, not as a length-matched
similar workload.

To prepare both datasets on Kaggle without allocating a GPU, run:

```bash
./run_nb_on_kaggle.sh --freeze-inputs
```

The runner downloads and validates both JSON files, then copies them into
`experiments/`. To use one in the next full notebook run, embed it into the
notebook's standard `frozen_timing_inputs.json` slot, then submit normally:

```bash
python3 experiments/embed_frozen_timing_inputs.py \
  --input experiments/frozen_xsum_inputs.json
./run_nb_on_kaggle.sh
```

Substitute `frozen_humaneval_inputs.json` to use HumanEval. Embedding changes
only the notebook copy of the input artifact; the original CNN/DailyMail JSON
remains available. Select the intended timing experiment separately.

The file records the tokenizer, selection rule, and SHA-256 digest. The CLI
loads `similar_ids` and `mixed_ids` directly; it does not tokenize these inputs
again.

## Experiments and results

`experiments/` contains the controlled correctness cases, cache-value oracles,
causal-offset reference, request-isolation checks, adaptive tests, main timing
harness, attention microbenchmark, and table/figure generator.

`results/` is the curated submission set. It includes:

- the 18 main configurations and three repetitions;
- PAD/SPLIT/reference attention results;
- the 32-input first-mismatch evidence;
- adaptive development/test results;
- BS8 bottleneck traces;
- the figures and essential raw logs cited by the report.

The full 744 MB Kaggle download directory is intentionally excluded. See
`results/manifest.json` for source run IDs, checksums, and code provenance.

## Correctness interpretation

The controlled cache, mask, position, EOS, output-limit, causal-offset,
permutation, and invalid-tail tests pass. The 32-input evidence collector found
BF16 near-tie argmax changes between execution shapes. These are retained and
reported: the repository does not replace exact-token checks with semantic
metrics. `results/correctness/` contains the first-mismatch logits, geometry,
cache comparisons, and per-layer float64 attention evidence.

## Supplied, reused, and original code

Supplied/reused infrastructure:

- Hugging Face `GenerationMixin`, `AssistedCandidateGenerator`, generation
  utilities, stopping criteria, and `DynamicCache`;
- Qwen2 model layers, RoPE/GQA implementation, model forward functions;
- PyTorch tensor operations and scaled-dot-product attention.

Original reproduction code:

- PAD independent batch advancement, token/KV packing, logical position and
  validity handling, assistant-cache synchronization, and per-request stopping;
- SPLIT attention dispatch and restoration of the common batched layout;
- BASS Algorithm 1 adaptive draft-length integration;
- controlled correctness tests, diagnostic oracles, benchmark harnesses,
  profiler ranges, CLI, result processing, and presentation diagrams.

`legacy/batch_shortest_prefix_diagnostic.py` is a historical diagnostic and is
not part of the production PAD/SPLIT patch. No copied Transformers
`generation/utils.py` or candidate-generator source is shipped in `bass/`.

## Reproduction record

- Core implementation commit used to identify the curated runs:
  `7805631082eeb45aa9125634cbca7daa388e0ab6`.
- Packaged source commit used by the GPU CLI smoke:
  `60c1006840b3c69f0ae130f67dcc4d7e92f26601`.
- New CLI runs record the current Git commit, model/tokenizer revisions,
  software versions, dtype, GPU, backend, and seed in their output JSON.
- Kaggle launches inject `BASS_SOURCE_COMMIT` because Kaggle kernel uploads do
  not include the local `.git` directory.
- The curated runs predate repository initialization; their immutable raw JSON
  is associated with the core implementation commit through
  `results/manifest.json` rather than being rewritten after measurement.
