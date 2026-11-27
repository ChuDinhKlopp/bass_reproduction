import os
import traceback

from IPython import get_ipython
from IPython.core.magic import register_cell_magic


# Edit this set before running the notebook. Use {"all"} to run every
# experiment, or choose any subset of the names listed below.
_configured_experiments = os.environ.get("BASS_EXPERIMENTS")
ENABLED_EXPERIMENTS = (
    {name.strip() for name in _configured_experiments.split(",") if name.strip()}
    if _configured_experiments is not None
    else {"pad_remaining_invariants"}
)
CONTINUE_ON_EXPERIMENT_ERROR = os.environ.get("BASS_CONTINUE_ON_ERROR", "0") == "1"
EXPERIMENT_FAILURES = []

AVAILABLE_EXPERIMENTS = {
    "correctness_bs1": "Recovered 32-prompt suite: first 8 requests at batch size 1",
    "correctness_bs4": "Recovered 32-prompt suite: next 8 requests in batches of 4",
    "correctness_bs8": "Recovered 32-prompt suite: final 16 requests in batches of 8",
    "case0_diagnostic": "AR/upstream/BATCH/PAD first-mismatch diagnostic at token 14",
    "mismatch_diagnostic": "Two-pass BS4 first-mismatch diagnostic for cases 12-15",
    "mismatch_evidence_32": "All-32 first-mismatch logits, cache, geometry, and attention evidence",
    "pad_stopping": "Physical width versus per-request EOS/output-limit diagnostic",
    "acceptance_semantics": "Natural correction, bonus, and cache catch-up assertions",
    "assistant_cache_validation": "Assistant K/V value and synchronization oracle",
    "sequence_comparison": "32-prompt AR/BATCH/PAD/SPLIT side-by-side text comparison",
    "flow_diagnostic": "Upstream/PAD/SPLIT tensor and attention-flow trace",
    "controlled_rejection_eos": "Controlled rejection and three EOS-source cases",
    "pad_remaining_invariants": "Cache reset, K/V poisoning, permutation, and mixed batch",
    "causal_offset_oracle": "Per-request attention reference for drafting and verification offsets",
    "split_controlled_semantics": "Direct SPLIT rejection, EOS, bonus, and cache-catch-up cases",
    "split_assistant_cache_validation": "Assistant K/V value oracle with SPLIT active",
    "split_isolation_invariants": "SPLIT invalid-tail poisoning and batch permutation isolation",
    "split_correctness_32": "Complete 32-input exact-token SPLIT correctness suite",
    "adaptive_draft_length": "BASS Algorithm 1 transitions and PAD/SPLIT changing-gamma correctness",
    "adaptive_fixed_regression": "Fixed-gamma output regression with adaptive mode disabled",
    "adaptive_bs8_benchmark": "Required PAD BS8 development gamma sweep and adaptive test comparison",
    "split_attention_microbenchmark": "PAD/SPLIT/reference attention timing and custom-CUDA need assessment",
    "padding_warning_regression": "Finished-row PAD placeholder and right-padding warning regression",
    "timing_benchmark": "Assignment 18-configuration correctness-qualified timing protocol",
    "performance_tables": "Render assignment main and attention tables plus figures",
}


def _experiment_enabled(name):
    return "all" in ENABLED_EXPERIMENTS or name in ENABLED_EXPERIMENTS


@register_cell_magic
def experiment(line, cell):
    """Execute a cell only when its experiment name is selected above."""

    name = line.strip()
    if name not in AVAILABLE_EXPERIMENTS:
        raise ValueError(
            f"Unknown experiment {name!r}. Choose from: {sorted(AVAILABLE_EXPERIMENTS)}"
        )
    if not _experiment_enabled(name):
        print(f"SKIP EXPERIMENT: {name}")
        return

    print(f"RUN EXPERIMENT: {name} — {AVAILABLE_EXPERIMENTS[name]}")
    shell = get_ipython()
    try:
        exec(compile(cell, f"<experiment:{name}>", "exec"), shell.user_ns, shell.user_ns)
    except Exception as error:
        if not CONTINUE_ON_EXPERIMENT_ERROR:
            raise
        traceback.print_exc()
        EXPERIMENT_FAILURES.append(
            {"selector": name, "type": type(error).__name__, "message": str(error)}
        )
        print(f"FAIL EXPERIMENT: {name}; continuing because BASS_CONTINUE_ON_ERROR=1")
    else:
        print(f"PASS EXPERIMENT: {name}")


unknown_experiments = set(ENABLED_EXPERIMENTS) - set(AVAILABLE_EXPERIMENTS) - {"all"}
if unknown_experiments:
    raise ValueError(f"Unknown ENABLED_EXPERIMENTS entries: {sorted(unknown_experiments)}")

print("Enabled experiments:", sorted(ENABLED_EXPERIMENTS))
print("Continue after experiment failure:", CONTINUE_ON_EXPERIMENT_ERROR)
for experiment_name, description in AVAILABLE_EXPERIMENTS.items():
    state = "ENABLED" if _experiment_enabled(experiment_name) else "disabled"
    print(f"  [{state:8}] {experiment_name}: {description}")
