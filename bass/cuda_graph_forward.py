"""Opt-in CUDA Graph replay for AR and PAD transformer forwards.

The generation loops and their DynamicCache bookkeeping remain unchanged. Each
captured short forward uses a private StaticCache with stable addresses; valid
K/V is copied in before replay and copied back afterward.
"""

from contextlib import contextmanager
from contextvars import ContextVar

import torch
from transformers.cache_utils import StaticCache
from transformers.modeling_outputs import BaseModelOutputWithPast

# Optional diagnostic: compare a graph forward with an eager forward from the
# same input and a cloned cache. It is never used by ordinary generation.
CUDA_GRAPH_FORWARD_OBSERVER = None
_GRAPH_ADAPTER_POOL = ContextVar("bass_graph_adapter_pool", default=None)


class _TargetGraph:
    def __init__(self, model, batch_size, query_length, max_cache_len, device):
        self.model = model
        self.query_length = query_length
        self.max_cache_len = max_cache_len
        self.cache = StaticCache(config=model.config, max_cache_len=max_cache_len)
        self.input_ids = torch.zeros((batch_size, query_length), device=device, dtype=torch.long)
        self.position_ids = torch.zeros_like(self.input_ids)
        self.attention_mask = torch.zeros((batch_size, max_cache_len), device=device, dtype=torch.long)
        self.cache_position = torch.zeros((query_length,), device=device, dtype=torch.long)
        self.graph = torch.cuda.CUDAGraph()
        self.hidden_states = None

    def _kwargs(self, model_inputs):
        kwargs = {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "position_ids": self.position_ids,
            "past_key_values": self.cache,
            "cache_position": self.cache_position,
            "use_cache": True,
        }
        for name in ("logits_to_keep", "num_logits_to_keep"):
            if name in model_inputs:
                kwargs[name] = model_inputs[name]
        if "return_dict" in model_inputs:
            kwargs["return_dict"] = model_inputs["return_dict"]
        return kwargs

    def _stage(self, model_inputs, source_cache, source_length):
        query_length = self.query_length
        self.input_ids.copy_(model_inputs["input_ids"])
        self.position_ids.copy_(model_inputs["position_ids"])
        self.attention_mask.zero_()
        self.attention_mask[:, : source_length + query_length].copy_(model_inputs["attention_mask"])
        self.cache_position.copy_(model_inputs["cache_position"])
        for destination, source in zip(self.cache.layers, source_cache.layers, strict=True):
            if not destination.is_initialized:
                raise RuntimeError("StaticCache must be initialized before staging K/V")
            destination.cumulative_length.fill_(source_length)
            if source_length:
                if not source.is_initialized:
                    raise ValueError("DynamicCache has missing initialized layer")
                destination.keys[:, :, :source_length, :].copy_(source.keys)
                destination.values[:, :, :source_length, :].copy_(source.values)

    def capture(self, model_inputs, source_cache, source_length):
        # Initialize StaticLayer tensors before capture; their addresses must stay fixed.
        self.attention_mask[:, : self.query_length] = 1
        self.cache_position.copy_(torch.arange(self.query_length, device=self.input_ids.device))
        self.position_ids.copy_(self.cache_position.unsqueeze(0).expand_as(self.position_ids))
        warmup_stream = torch.cuda.Stream(device=self.input_ids.device)
        warmup_stream.wait_stream(torch.cuda.current_stream(self.input_ids.device))
        with torch.cuda.stream(warmup_stream):
            with torch.no_grad():
                self.model(**self._kwargs(model_inputs))
                # The first call initializes StaticCache layers. Compiled Qwen
                # has a different graph once those layers are initialized;
                # warm that branch before entering CUDA graph capture.
                self.model(**self._kwargs(model_inputs))
        torch.cuda.current_stream(self.input_ids.device).wait_stream(warmup_stream)
        self._stage(model_inputs, source_cache, source_length)
        with torch.cuda.graph(self.graph):
            captured = self.model(**self._kwargs(model_inputs))
        self.hidden_states = captured.last_hidden_state

    def replay(self, model_inputs, source_cache, source_length):
        self._stage(model_inputs, source_cache, source_length)
        self.graph.replay()
        output_length = source_length + self.query_length
        for destination, source in zip(source_cache.layers, self.cache.layers, strict=True):
            destination.keys = source.keys[:, :, :output_length, :].clone()
            destination.values = source.values[:, :, :output_length, :].clone()
            destination.dtype = destination.keys.dtype
            destination.device = destination.keys.device
            destination.is_initialized = True
        return BaseModelOutputWithPast(
            last_hidden_state=self.hidden_states.clone(), past_key_values=source_cache
        )


class StaticKVGraphVerifier:
    """Capture one Qwen transformer forward per query width; keep the outer cache dynamic."""

    def __init__(self, model, batch_size, max_cache_len, max_allowed_len, device):
        if device.type != "cuda":
            raise ValueError("CUDA Graph target verification requires a CUDA device")
        self.model = model
        self.batch_size = batch_size
        self.max_cache_len = max_cache_len
        self.max_allowed_len = max_allowed_len
        self.device = device
        self.graphs = {}
        self.replays = 0
        self.captures = 0
        self.capacity_growths = 0

    def __call__(self, model_inputs):
        allowed = {
            "input_ids", "attention_mask", "position_ids", "cache_position",
            "past_key_values", "use_cache", "logits_to_keep", "num_logits_to_keep",
            "return_dict", "output_attentions", "output_hidden_states", "inputs_embeds",
        }
        unsupported = set(model_inputs) - allowed
        if unsupported:
            raise NotImplementedError(f"Target CUDA Graph does not support input keys: {sorted(unsupported)}")
        if model_inputs.get("output_attentions") or model_inputs.get("output_hidden_states"):
            raise NotImplementedError("CUDA Graph model forward supports logits-only output")
        if model_inputs.get("inputs_embeds") is not None:
            raise NotImplementedError("CUDA Graph model forward requires input_ids")
        for name in ("input_ids", "past_key_values"):
            if model_inputs.get(name) is None:
                raise ValueError(f"Target CUDA Graph requires {name}")
        source_cache = model_inputs["past_key_values"]
        if not hasattr(source_cache, "layers") or any(getattr(layer, "is_sliding", False) for layer in source_cache.layers):
            raise NotImplementedError("Target CUDA Graph supports full-attention layer caches only")
        source_length = source_cache.get_seq_length()
        batch_size, query_length = model_inputs["input_ids"].shape
        if model_inputs.get("attention_mask") is None or model_inputs.get("position_ids") is None:
            # Qwen's eager forward treats a missing mask as fully valid and
            # infers positions from the physical cache length. The graph still
            # needs fixed-size input buffers, so stage those same values.
            model_inputs = dict(model_inputs)
            if model_inputs.get("attention_mask") is None:
                model_inputs["attention_mask"] = torch.ones(
                    (batch_size, source_length + query_length),
                    device=self.device,
                    dtype=torch.long,
                )
            if model_inputs.get("position_ids") is None:
                model_inputs["position_ids"] = torch.arange(
                    source_length, source_length + query_length, device=self.device
                ).unsqueeze(0).expand(batch_size, -1)
        if batch_size != self.batch_size or model_inputs["position_ids"].shape != (batch_size, query_length):
            raise ValueError("Target CUDA Graph input geometry changed")
        if model_inputs["attention_mask"].shape != (batch_size, source_length + query_length):
            raise ValueError("Target CUDA Graph attention mask is not aligned with cache and query")
        if model_inputs.get("cache_position") is not None and model_inputs["cache_position"].shape != (query_length,):
            raise ValueError("Target CUDA Graph requires a shared [Q] physical cache_position")
        if model_inputs.get("cache_position") is None:
            model_inputs = dict(model_inputs)
            model_inputs["cache_position"] = torch.arange(
                source_length, source_length + query_length, device=self.device
            )
        required_length = source_length + query_length
        if required_length > self.max_allowed_len:
            raise RuntimeError(
                "Physical cache width exceeded the configured maximum progress: "
                f"source={source_length}, query={query_length}, limit={self.max_allowed_len}"
            )
        if required_length > self.max_cache_len:
            # Independent rows can alternate as the longest accepted prefix.
            # Discard the old fixed-address graphs and capture at a larger width.
            self.graphs.clear()
            self.max_cache_len = min(self.max_allowed_len, max(required_length, 2 * self.max_cache_len))
            self.capacity_growths += 1
        if query_length not in self.graphs:
            graph = _TargetGraph(self.model, batch_size, query_length, self.max_cache_len, self.device)
            graph.capture(model_inputs, source_cache, source_length)
            self.graphs[query_length] = graph
            self.captures += 1
        output = self.graphs[query_length].replay(model_inputs, source_cache, source_length)
        self.replays += 1
        return output


class _OriginalForward:
    """Call the model's unpatched forward while the instance hook is installed."""

    def __init__(self, model):
        self.config = model.config
        self.forward = model.forward

    def __call__(self, **kwargs):
        return self.forward(**kwargs)


class CoreGraphAdapter:
    """Intercept short Qwen transformer forwards below HF generate()."""

    def __init__(self, model, batch_size, max_cache_len, max_allowed_len, device, role):
        if not hasattr(model, "model"):
            raise NotImplementedError("CUDA Graph mode requires a Qwen-style transformer body")
        self.parent_model = model
        self.role = role
        self.model = model.model
        self.original = _OriginalForward(self.model)
        self.verifier = StaticKVGraphVerifier(
            self.original, batch_size, max_cache_len, max_allowed_len, device
        )

    def _forward(self, *args, **kwargs):
        if args or kwargs.get("input_ids") is None:
            return self.original.forward(*args, **kwargs)
        if kwargs["input_ids"].shape[1] > 9 or kwargs.get("past_key_values") is None:
            return self.original.forward(**kwargs)
        observer = CUDA_GRAPH_FORWARD_OBSERVER
        if observer is None:
            return self.verifier(kwargs)
        import copy

        eager_kwargs = dict(kwargs)
        eager_kwargs["past_key_values"] = copy.deepcopy(kwargs["past_key_values"])
        source_length = kwargs["past_key_values"].get_seq_length()
        eager_output = self.original.forward(**eager_kwargs)
        graph_output = self.verifier(kwargs)
        observer(
            role=self.role,
            model=self.parent_model,
            model_inputs=kwargs,
            source_length=source_length,
            eager_output=eager_output,
            graph_output=graph_output,
        )
        return graph_output

    @contextmanager
    def patch_forward(self):
        had_override = "forward" in self.model.__dict__
        previous = self.model.forward
        self.model.forward = self._forward
        try:
            yield
        finally:
            if had_override:
                self.model.forward = previous
            else:
                delattr(self.model, "forward")


@contextmanager
def reuse_graph_adapters(pool):
    """Keep captured forwards across warmup and timed calls in one configuration."""
    token = _GRAPH_ADAPTER_POOL.set(pool)
    try:
        yield
    finally:
        _GRAPH_ADAPTER_POOL.reset(token)


def get_graph_adapter(model, batch_size, max_cache_len, max_allowed_len, device, role):
    pool = _GRAPH_ADAPTER_POOL.get()
    if pool is None:
        return CoreGraphAdapter(model, batch_size, max_cache_len, max_allowed_len, device, role)
    key = (id(model), role, batch_size, max_cache_len, max_allowed_len, device)
    if key not in pool:
        pool[key] = CoreGraphAdapter(model, batch_size, max_cache_len, max_allowed_len, device, role)
    return pool[key]
