"""Minimal integration boundary for the PAD/SPLIT decoding functions."""

import copy
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch


@contextmanager
def patched_assisted_decoder(model, decoding_fn):
    """Temporarily replace only the model class's assisted-decoding method.

    All other generation behavior comes directly from the installed, pinned
    Hugging Face Transformers package.
    """

    model_class = type(model)
    had_class_override = "_assisted_decoding" in model_class.__dict__
    original = model_class._assisted_decoding
    model_class._assisted_decoding = decoding_fn
    try:
        yield
    finally:
        if had_class_override:
            model_class._assisted_decoding = original
        else:
            delattr(model_class, "_assisted_decoding")


@contextmanager
def same_tokenizer_validation(
    model, assistant_model, tokenizer, assistant_tokenizer, *, encoding_equal_at_load
):
    """Allow identical tokenizers with different padded embedding capacities.

    Transformers 5.20.2 compares model config vocab sizes during assisted-mode
    validation. Give only that validator an assistant config with the target
    size; generation still uses the real assistant model and its original config.
    """
    target_size = model.config.get_text_config().vocab_size
    assistant_size = assistant_model.config.get_text_config().vocab_size
    if target_size == assistant_size:
        yield
        return

    vocab_equal = tokenizer.get_vocab() == assistant_tokenizer.get_vocab()
    specials_equal = tokenizer.special_tokens_map == assistant_tokenizer.special_tokens_map
    chat_equal = tokenizer.chat_template == assistant_tokenizer.chat_template
    if not (encoding_equal_at_load and vocab_equal and specials_equal and chat_equal):
        raise ValueError(
            "PAD/SPLIT require identical target and assistant tokenizers: "
            f"initial_encoding={encoding_equal_at_load}, vocabulary={vocab_equal}, "
            f"special_tokens={specials_equal}, chat_template={chat_equal}"
        )

    validation_config = copy.deepcopy(assistant_model.config)
    validation_config.get_text_config().vocab_size = target_size
    validation_assistant = SimpleNamespace(config=validation_config)
    original_validator = model._validate_generation_mode

    def validate(generation_mode, generation_config, generation_mode_kwargs):
        if generation_mode_kwargs.get("assistant_model") is assistant_model:
            generation_mode_kwargs = {
                **generation_mode_kwargs,
                "assistant_model": validation_assistant,
            }
        return original_validator(generation_mode, generation_config, generation_mode_kwargs)

    with patch.object(model, "_validate_generation_mode", validate):
        yield
