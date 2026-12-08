# Submission builders

## What the experiment does

`build_kaggle_model_submission.py` builds the self-contained Qwen2.5-3B/T4
notebook. `build_frozen_inputs_submission.py` builds the CPU-only notebook that
freezes XSum and HumanEval inputs. These are packaging tools, not decoding
benchmarks.

The current 3B submission uses FP16 on Kaggle T4, compiles both model forwards
with `torch.compile(..., mode="default")`, and runs the first 160 HumanEval
tasks with the same methods, batch sizes, draft lengths, and output-token cap
as the Modal 14B setup. The Kaggle builder changes the target model and dtype
in its staged notebook; it does not modify the checked-in Modal notebook.

## Results

Successful local builds produce staged notebooks and `kernel-metadata.json`.
The builders do not produce throughput or pass@1 numbers; their submitted
notebooks write those artifacts after execution.

## Reproduce

```bash
python3 experiments/runners/build_kaggle_model_submission.py \
  --model qwen2.5-3b --output-dir /tmp/bass-kaggle-3b
python3 experiments/runners/build_frozen_inputs_submission.py \
  --output-dir /tmp/bass-frozen-inputs
```

To submit, use `./run_nb_on_kaggle.sh --model qwen2.5-3b` or
`./run_nb_on_kaggle.sh --freeze-inputs` from the repository root.
