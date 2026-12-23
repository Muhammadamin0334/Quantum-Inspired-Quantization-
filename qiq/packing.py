"""Utilities for packing and unpacking signed INT4 values."""

import numpy as np


def pack_int4(values: np.ndarray) -> np.ndarray:
    """
    Pack signed INT4 values into bytes.

    Each byte stores two signed 4-bit integers using
    two's-complement representation.

    Accepted range: [-8, 7].
    """
    original = np.asarray(values)

    if not np.issubdtype(original.dtype, np.integer):
        raise TypeError("INT4 input must contain integer values.")

    x = original.reshape(-1).astype(np.int16)

    if np.any(x < -8) or np.any(x > 7):
        raise ValueError("INT4 values must be in [-8, 7].")

    nibbles = (x & 0x0F).astype(np.uint8)

    # Pad an odd number of values with one zero nibble.
    if nibbles.size % 2:
        nibbles = np.concatenate(
            [nibbles, np.zeros(1, dtype=np.uint8)]
        )

    packed = (
        nibbles[0::2]
        | (nibbles[1::2] << 4)
    )

    return packed.astype(np.uint8)


def unpack_int4(
    packed: np.ndarray,
    count: int
) -> np.ndarray:
    """
    Unpack signed INT4 values from bytes.

    Parameters
    ----------
    packed:
        Array of packed uint8 bytes.
    count:
        Number of original INT4 values to recover.
    """
    if not isinstance(count, (int, np.integer)):
        raise TypeError("count must be an integer.")

    if count < 0:
        raise ValueError("count cannot be negative.")

    p = np.asarray(packed, dtype=np.uint8).reshape(-1)

    if count > p.size * 2:
        raise ValueError(
            "count exceeds the packed payload capacity."
        )

    out = np.empty(p.size * 2, dtype=np.int8)

    out[0::2] = (p & 0x0F).astype(np.int8)
    out[1::2] = ((p >> 4) & 0x0F).astype(np.int8)

    # Convert unsigned nibble values 8..15 to -8..-1.
    out[out >= 8] -= 16

    return out[:count]
