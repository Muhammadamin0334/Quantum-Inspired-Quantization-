"""Basic QIQ matrix quantization example."""

import numpy as np

from qiq import qiq_quantize, qiq_dequantize


rng = np.random.default_rng(7)

weight = rng.normal(
    0,
    0.02,
    size=(128, 256)
).astype(np.float32)

state = qiq_quantize(
    weight,
    rank=8,
    seed=42
)

reconstructed = qiq_dequantize(state)

mse = float(
    np.mean((weight - reconstructed) ** 2)
)

mae = float(
    np.mean(np.abs(weight - reconstructed))
)

relative_error = float(
    np.linalg.norm(weight - reconstructed)
    / (np.linalg.norm(weight) + 1e-12)
)

payload_bytes = (
    state.packed_int4.nbytes
    + state.scales.nbytes
    + state.coefficients.nbytes
    + state.basis.nbytes
)

original_bytes = weight.nbytes

print("=" * 55)
print("QIQ BASIC QUANTIZATION EXAMPLE")
print("=" * 55)

print("Original shape:", weight.shape)
print("Original matrix bytes:", original_bytes)
print("Packed INT4 bytes:", state.packed_int4.nbytes)
print("Scale bytes:", state.scales.nbytes)
print("Coefficient bytes:", state.coefficients.nbytes)
print("Basis bytes:", state.basis.nbytes)
print("Total array payload bytes:", payload_bytes)
print("Reconstruction MSE:", mse)
print("Reconstruction MAE:", mae)
print("Relative Frobenius error:", relative_error)

print("=" * 55)
print("Note: payload excludes Python object and metadata overhead.")
print("=" * 55)
