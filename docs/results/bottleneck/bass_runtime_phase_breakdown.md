# BS8 PAD/SPLIT runtime-phase breakdown

Durations are host-side `record_function` scope attribution from the focused
PyTorch profiler run. The first assistant and target forwards are combined as
**prefill-inclusive** because they include both prompt prefill and the first
draft/verification. CUDA is asynchronous: a synchronizing acceptance operation
can inherit GPU work enqueued by target verification, so columns must not be
interpreted as independent kernel totals.

| Method | Workload | Rounds | Total (s) | First round, prefill-inclusive | Later drafting | Later verification | Acceptance / synchronization | Cache updates | Control |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| pad | mixed | 6 | 17.50 | 46.5% | 9.2% | 2.5% | 38.5% | 1.0% | 2.3% |
| split | mixed | 6 | 26.51 | 57.3% | 28.7% | 11.5% | 1.7% | 0.7% | 0.1% |
| pad | similar | 7 | 9.32 | 39.4% | 18.2% | 5.3% | 33.7% | 1.8% | 1.5% |
| split | similar | 7 | 21.71 | 20.6% | 47.3% | 16.3% | 14.2% | 0.9% | 0.7% |

The table confirms that cache packing and Python control are small in these
traces. SPLIT's additional time is concentrated in assistant drafting and target
verification, where per-row compaction, stream dispatch and multiple SDPA calls
replace PAD's single batched attention call. The separate attention microbenchmark
isolates that launch cost without synchronization-attribution ambiguity.
