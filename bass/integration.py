"""Minimal integration boundary for the PAD/SPLIT decoding functions."""

from contextlib import contextmanager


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
