# Frozen benchmark inputs

## What the experiment does

`prepare_frozen_timing_inputs.py` selects and tokenizes CNN/DailyMail, XSum, or
HumanEval prompts. The JSON files retain the selected prompt IDs, tokenizer,
and content hash. `all_humaneval_164_inputs.py` embeds the 164-task set for a
self-contained Kaggle submission. `embed_frozen_timing_inputs.py` refreshes
the notebook's embedded input asset and timing cells.

## Results

- `frozen_timing_inputs.json`: 80 CNN/DailyMail records, SHA256
  `7fad591da4b71650a4e9b87eb7ce5230c1443ff95911cce889d37c8df5db8fb6`.
- `frozen_humaneval_all164_7b.json`: 164 HumanEval records, SHA256
  `51fc771c40aa5fc13f4e4afa43f8d16f4c2f55881a8b092c69cd4ac85b4d3a48`.
- `frozen_xsum_inputs.json`: 80 XSum records, SHA256
  `c594e74ed9c75fb6408706b4e232a3072ae9314eab17bd4496565e22daf92e57`.

The other frozen JSON files cover focused 7B/OPT diagnostics and smaller
HumanEval subsets. Input hashes identify comparable runs; they are not scores.

## Reproduce

```bash
python3 -m experiments.inputs.prepare_frozen_timing_inputs \
  --dataset humaneval --output /tmp/frozen_humaneval_inputs.json
python3 -m experiments.inputs.embed_frozen_timing_inputs \
  --input experiments/inputs/frozen_timing_inputs.json
```

The second command edits the notebook's embedded asset; run it only when
changing the selected frozen dataset.
