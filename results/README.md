# Curated result set

This directory contains only artifacts used by the report and presentation.
The full `kaggle-output/` directory remains local and is ignored by Git.

| Area | Authoritative artifact | Source run |
|---|---|---|
| Main 18 configurations | `main/bass_main_timing_results.json` | `20261126-102115` |
| Main and attention tables | `main/bass_performance_tables.{json,md}` | `20261126-102115` |
| Correctness evidence | `correctness/bass_mismatch_evidence_32.{json,md}` | `20261125-204555` |
| Adaptive experiment | `adaptive/bass_adaptive_results.json` | `20261125-161737` |
| Bottleneck trace summary | `bottleneck/bass_trace_timing_results.json` | `20261126-215010` |
| CLI GPU correctness smoke | `smoke/bass_cli_smoke.json` | `20261128-061957` |

The `logs/` files are the corresponding raw notebook text logs. Figures are in
`figures/`. Checksums and code provenance are recorded in `manifest.json`.
