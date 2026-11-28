# Curated result documentation

The authoritative JSON, figures, and logs used by the report remain under
`results/`. Human-readable Markdown tables and evidence summaries are grouped
here under `docs/results/`. The full `kaggle-output/` directory remains local
and is ignored by Git.

| Area | Authoritative artifact | Source run |
|---|---|---|
| Main 18 configurations | `results/main/bass_main_timing_results.json` | `20261126-102115` |
| Main and attention tables | `results/main/bass_performance_tables.json` and `docs/results/main/bass_performance_tables.md` | `20261126-102115` |
| Correctness evidence | `results/correctness/bass_mismatch_evidence_32.json` and `docs/results/correctness/bass_mismatch_evidence_32.md` | `20261125-204555` |
| Adaptive experiment | `results/adaptive/bass_adaptive_results.json` | `20261125-161737` |
| Bottleneck trace summary | `results/bottleneck/bass_trace_timing_results.json` | `20261126-215010` |
| Runtime-phase breakdown | `results/bottleneck/bass_runtime_phase_breakdown.json` and `docs/results/bottleneck/bass_runtime_phase_breakdown.md` | `20261126-215010` |
| CLI GPU correctness smoke | `results/smoke/bass_cli_smoke.json` | `20261128-061957` |

The corresponding raw notebook logs are in `results/logs/`; figures are in
`results/figures/`. Checksums and code provenance are recorded in
`results/manifest.json`.
