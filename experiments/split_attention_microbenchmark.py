import json
from types import SimpleNamespace

import torch
import torch.nn.functional as F

import bass.split_assisted_decoding as split_bench_module


SPLIT_BENCH_WARMUP = 10
SPLIT_BENCH_ITERATIONS = 50
SPLIT_BENCH_QUERY_LENGTHS = (1, 5)
SPLIT_BENCH_PATTERNS = {
    4: {
        "uniform": [512, 512, 512, 512],
        "mixed": [128, 256, 640, 1024],
    },
    8: {
        "uniform": [512] * 8,
        "mixed": [128, 256, 640, 1024] * 2,
    },
}

if DEVICE.type != "cuda":
    raise RuntimeError("SPLIT attention microbenchmark requires CUDA")

bench_heads = int(model.config.num_attention_heads)
bench_kv_heads = int(model.config.num_key_value_heads)
bench_groups = bench_heads // bench_kv_heads
bench_head_dim = int(model.config.hidden_size // bench_heads)
bench_dtype = next(model.parameters()).dtype
bench_module = SimpleNamespace(
    num_key_value_groups=bench_groups,
    layer_idx=0,
    config=SimpleNamespace(hidden_size=int(model.config.hidden_size)),
)


def _bench_mask(lengths, query_length, device):
    maximum = max(lengths)
    mask = torch.zeros((len(lengths), 1, query_length, maximum), dtype=torch.bool, device=device)
    for row, valid_length in enumerate(lengths):
        start = maximum - valid_length
        history = valid_length - query_length
        assert history >= 0
        for query_index in range(query_length):
            visible = history + query_index + 1
            mask[row, 0, query_index, start : start + visible] = True
    return mask


def _pad_attention(query, key, value, mask):
    repeated_key = key.repeat_interleave(bench_groups, dim=1)
    repeated_value = value.repeat_interleave(bench_groups, dim=1)
    return F.scaled_dot_product_attention(
        query,
        repeated_key,
        repeated_value,
        attn_mask=mask,
        dropout_p=0.0,
        scale=bench_head_dim**-0.5,
        is_causal=False,
    ).transpose(1, 2).contiguous()


def _streamed_split_attention(query, key, value, mask):
    return split_bench_module.split_sdpa_attention_forward(
        bench_module,
        query,
        key,
        value,
        mask,
        dropout=0.0,
        scaling=bench_head_dim**-0.5,
    )[0]


def _sequential_split_reference(query, key, value, mask):
    rows = [
        split_bench_module._split_sdpa_row(
            bench_module,
            query,
            key,
            value,
            mask,
            row,
            0.0,
            bench_head_dim**-0.5,
        )
        for row in range(query.shape[0])
    ]
    return torch.cat(rows, dim=0)


def _bench_time(function, *arguments):
    for _ in range(SPLIT_BENCH_WARMUP):
        function(*arguments)
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(SPLIT_BENCH_ITERATIONS):
        function(*arguments)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / SPLIT_BENCH_ITERATIONS


def _relative_l2(actual, expected):
    actual = actual.float()
    expected = expected.float()
    return float((actual - expected).norm().div(expected.norm().clamp_min(1e-12)).item())


split_benchmark_results = []
torch.manual_seed(SEED)
for batch_size, patterns in SPLIT_BENCH_PATTERNS.items():
    for pattern_name, lengths in patterns.items():
        maximum = max(lengths)
        padding_fraction = 1.0 - sum(lengths) / (batch_size * maximum)
        for query_length in SPLIT_BENCH_QUERY_LENGTHS:
            query = torch.randn(
                batch_size,
                bench_heads,
                query_length,
                bench_head_dim,
                device=DEVICE,
                dtype=bench_dtype,
            )
            key = torch.randn(
                batch_size,
                bench_kv_heads,
                maximum,
                bench_head_dim,
                device=DEVICE,
                dtype=bench_dtype,
            )
            value = torch.randn_like(key)
            mask = _bench_mask(lengths, query_length, DEVICE)

            reference = _sequential_split_reference(query, key, value, mask)
            pad_output = _pad_attention(query, key, value, mask)
            split_output = _streamed_split_attention(query, key, value, mask)
            pad_error = _relative_l2(pad_output, reference)
            split_error = _relative_l2(split_output, reference)
            assert pad_error <= 0.02
            assert split_error <= 0.02

            pad_ms = _bench_time(_pad_attention, query, key, value, mask)
            split_ms = _bench_time(_streamed_split_attention, query, key, value, mask)
            sequential_ms = _bench_time(_sequential_split_reference, query, key, value, mask)
            record = {
                "batch_size": batch_size,
                "pattern": pattern_name,
                "kv_lengths": lengths,
                "query_length": query_length,
                "padding_fraction": padding_fraction,
                "dtype": str(bench_dtype),
                "heads": bench_heads,
                "kv_heads": bench_kv_heads,
                "head_dim": bench_head_dim,
                "pad_ms": pad_ms,
                "streamed_split_ms": split_ms,
                "sequential_split_ms": sequential_ms,
                "streamed_split_over_pad": split_ms / pad_ms,
                "streamed_over_sequential": split_ms / sequential_ms,
                "pad_relative_l2": pad_error,
                "split_relative_l2": split_error,
                "pad_attention_launches_per_call": 1,
                "split_attention_launches_per_call": batch_size,
            }
            split_benchmark_results.append(record)
            print("SPLIT ATTENTION MICROBENCH:", json.dumps(record))


mixed_slowdowns = [
    record["streamed_split_over_pad"]
    for record in split_benchmark_results
    if record["pattern"] == "mixed"
]
custom_cuda_recommended = min(mixed_slowdowns) > 1.0
print("CUSTOM CUDA NEED ASSESSMENT")
print("mixed SPLIT/PAD ratios:", mixed_slowdowns)
print("custom CUDA optimization recommended:", custom_cuda_recommended)
print(
    "Interpretation: a recommendation means launch/compaction overhead still outweighs "
    "saved padded attention in every mixed-length case; it does not claim a custom kernel is implemented."
)
print("SPLIT ATTENTION MICROBENCHMARK: PASS")
