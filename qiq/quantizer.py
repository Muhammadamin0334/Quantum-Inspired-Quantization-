"""QIQ matrix quantization and reconstruction."""

from dataclasses import dataclass
import numpy as np

from .packing import pack_int4, unpack_int4


@dataclass
class QIQQuantizedTensor:
    """Container for a QIQ-encoded matrix."""

    packed_int4: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    basis: np.ndarray
    original_shape: tuple
    padded_columns: int
    rank: int
    metadata: dict


def make_fixed_trigonometric_basis(
    columns: int,
    rank: int,
    seed: int = 42
) -> np.ndarray:
    """Create a deterministic normalized cosine basis."""

    if columns < 1:
        raise ValueError("columns must be positive.")

    if rank < 1:
        raise ValueError("rank must be positive.")

    rng = np.random.default_rng(seed)

    frequencies = rng.uniform(
        0.0, np.pi, size=rank
    )

    phases = rng.uniform(
        0.0, 2.0 * np.pi, size=rank
    )

    positions = np.arange(
        columns, dtype=np.float32
    )

    basis = np.cos(
        frequencies[:, None] * positions[None, :]
        + phases[:, None]
    )

    norms = np.linalg.norm(
        basis, axis=1, keepdims=True
    )

    basis /= np.maximum(norms, 1e-8)

    return basis.astype(np.float32)


def qiq_quantize(
    weight,
    rank: int = 8,
    seed: int = 42
) -> QIQQuantizedTensor:
    """
    Quantize a two-dimensional weight matrix.

    The input shape is [out_features, in_features].

    The representation contains:
      - packed signed INT4 values;
      - row-wise scales;
      - FP16 reconstruction coefficients;
      - an FP16 fixed reconstruction basis.

    This function operates on a supplied matrix. It does not
    automatically modify or integrate a complete neural network.
    """

    if not isinstance(rank, (int, np.integer)) or rank < 1:
        raise ValueError("rank must be a positive integer.")

    if not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer.")

    w = np.asarray(weight, dtype=np.float32)

    if w.ndim != 2:
        raise ValueError(
            "Expected a 2D matrix "
            "[out_features, in_features]."
        )

    if w.shape[0] < 1 or w.shape[1] < 1:
        raise ValueError("Input matrix cannot be empty.")

    if not np.isfinite(w).all():
        raise ValueError(
            "Input matrix contains NaN or infinity."
        )

    rows, cols = w.shape

    # INT4 packing requires an even number of values.
    padded_cols = cols + (cols % 2)

    wp = np.zeros(
        (rows, padded_cols),
        dtype=np.float32
    )

    wp[:, :cols] = w

    # Row-wise symmetric INT4 quantization.
    max_abs = np.max(
        np.abs(wp),
        axis=1,
        keepdims=True
    )

    scales = np.where(
        max_abs > 0,
        max_abs / 7.0,
        1.0
    ).astype(np.float32)

    q = np.clip(
        np.round(wp / scales),
        -7,
        7
    ).astype(np.int8)

    dequant_int4 = q.astype(np.float32) * scales

    # Residual reconstruction.
    basis = make_fixed_trigonometric_basis(
        padded_cols,
        int(rank),
        int(seed)
    )

    residual = wp - dequant_int4

    gram = basis @ basis.T

    regularization = (
        np.eye(rank, dtype=np.float32) * 1e-6
    )

    coefficients = (
        residual
        @ basis.T
        @ np.linalg.inv(gram + regularization)
    )

    return QIQQuantizedTensor(
        packed_int4=pack_int4(q.reshape(-1)),
        scales=scales.reshape(rows).astype(np.float16),
        coefficients=coefficients.astype(np.float16),
        basis=basis.astype(np.float16),
        original_shape=(rows, cols),
        padded_columns=padded_cols,
        rank=int(rank),
        metadata={
            "method": (
                "rowwise_symmetric_int4_plus_"
                "structured_residual_reconstruction"
            ),
            "seed": int(seed),
            "int4_range": [-7, 7],
            "residual_dtype": "float16",
            "basis_dtype": "float16",
            "version": "0.1.0",
        },
    )


def qiq_dequantize(
    state: QIQQuantizedTensor,
    dtype=np.float32
) -> np.ndarray:
    """Reconstruct a matrix from its QIQ representation."""

    if not isinstance(state, QIQQuantizedTensor):
        raise TypeError(
            "state must be a QIQQuantizedTensor."
        )

    rows, cols = state.original_shape

    expected_count = rows * state.padded_columns

    q = unpack_int4(
        state.packed_int4,
        expected_count
    )

    q = q.reshape(
        rows,
        state.padded_columns
    ).astype(np.float32)

    scales = np.asarray(
        state.scales,
        dtype=np.float32
    ).reshape(rows, 1)

    basis = np.asarray(
        state.basis,
        dtype=np.float32
    )

    coefficients = np.asarray(
        state.coefficients,
        dtype=np.float32
    )

    restored = q * scales + coefficients @ basis

    return restored[:, :cols].astype(dtype)
