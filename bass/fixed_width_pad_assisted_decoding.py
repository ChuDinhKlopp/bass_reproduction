"""Fixed-physical-width PAD control using the existing PAD decoding flow."""

from bass.pad_assisted_decoding import _pad_assisted_decoding


def _fixed_width_pad_assisted_decoding(self, *args, **kwargs):
    """Keep every verified draft slot while advancing each request independently."""
    return _pad_assisted_decoding(self, *args, bass_fixed_width=True, **kwargs)
