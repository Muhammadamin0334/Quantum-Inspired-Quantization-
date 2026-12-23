import numpy as np
import pytest

from qiq.packing import pack_int4, unpack_int4
from qiq.quantizer import qiq_quantize, qiq_dequantize


def test_int4_pack_unpack_roundtrip():
    values = np.array(
        [-8, -7, -1, 0, 1, 7, 3],
        dtype=np.int8
    )

    packed = pack_int4(values)
    restored = unpack_int4(packed, len(values))

    assert np.array_equal(values, restored)


def test_pack_rejects_out_of_range_values():
    with pytest.raises(ValueError):
        pack_int4(np.array([-9, 0, 1], dtype=np.int16))

    with pytest.raises(ValueError):
        pack_int4(np.array([0, 8], dtype=np.int16))


def test_pack_rejects_non_integer_values():
    with pytest.raises(TypeError):
        pack_int4(np.array([1.0, 2.0]))


def test_qiq_output_shape_and_finite_values():
    rng = np.random.default_rng(0)

    weight = rng.normal(
        size=(7, 13)
    ).astype(np.float32)

    state = qiq_quantize(
        weight,
        rank=4,
        seed=3
    )

    restored = qiq_dequantize(state)

    assert restored.shape == weight.shape
    assert np.isfinite(restored).all()


def test_zero_matrix():
    weight = np.zeros(
        (4, 9),
        dtype=np.float32
    )

    restored = qiq_dequantize(
        qiq_quantize(weight, rank=3)
    )

    assert np.allclose(
        restored,
        weight,
        atol=1e-6
    )


def test_rectangular_matrix():
    rng = np.random.default_rng(11)

    weight = rng.normal(
        size=(5, 17)
    ).astype(np.float32)

    restored = qiq_dequantize(
        qiq_quantize(weight, rank=5)
    )

    assert restored.shape == weight.shape
    assert np.isfinite(restored).all()


def test_invalid_dimensions():
    with pytest.raises(ValueError):
        qiq_quantize(np.array([1, 2, 3]))

    with pytest.raises(ValueError):
        qiq_quantize(np.zeros((0, 5)))


def test_invalid_rank():
    with pytest.raises(ValueError):
        qiq_quantize(
            np.ones((3, 4)),
            rank=0
        )


def test_non_finite_input():
    weight = np.ones((3, 4), dtype=np.float32)
    weight[0, 0] = np.nan

    with pytest.raises(ValueError):
        qiq_quantize(weight)
