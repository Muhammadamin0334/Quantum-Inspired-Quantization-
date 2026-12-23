# QIQ — Quantum-Inspired Quantization

**A quantization framework for low-bit weight representation and structured residual reconstruction.**

QIQ (Quantum-Inspired Quantization) is a framework designed to combine compact signed INT4 weight representation with trigonometric residual reconstruction. It aims to preserve information lost during low-bit quantization by representing the quantization residual through a deterministic, fixed feature basis.

The framework combines row-wise symmetric INT4 quantization, efficient byte-level packing, and FP16 residual representation in a unified architecture.

---

## Overview

Conventional low-bit quantization reduces the numerical precision of model weights to decrease their storage requirements. However, quantization introduces reconstruction errors because the original floating-point values cannot always be represented accurately using a limited number of bits.

QIQ addresses this through a two-stage approach:

1. **INT4 Weight Quantization:** Converts a floating-point weight matrix into a compact signed INT4 representation using row-wise scaling and two-value-per-byte packing.
2. **Residual Reconstruction:** Represents the remaining quantization error using a fixed trigonometric feature basis and a coefficient matrix.

The final reconstructed weight matrix combines the compact INT4 representation with the approximated residual.

### Core Components

- **Row-wise Symmetric INT4:** Independent scaling for each row of the weight matrix.
- **INT4 Byte Packing:** Stores two signed 4-bit values in each byte.
- **Fixed Trigonometric Basis:** Uses deterministic cosine features to represent residual information.
- **Residual Coefficients:** Represents the residual through a compact coefficient matrix.
- **FP16 Representation:** Stores scales, residual coefficients and basis values in half precision.
- **Optional QIA Projection:** Provides an additive feature-based adapter layer for neural network projections.

---

## Architecture

QIQ uses two main stages to represent and reconstruct a weight matrix.

### Stage 1: Row-wise INT4 Quantization

Let the original weight matrix be:

$$
W \in \mathbb{R}^{m \times n}
$$

where $m$ represents the number of rows and $n$ represents the number of columns.

For each row $i$, the quantization scale is calculated as:

$$
s_i = \frac{\max_j |W_{ij}|}{7}
$$

For an all-zero row, the implementation uses a scale of $1$ to avoid division by zero.

The quantized weights are calculated as:

$$
Q_{ij} =
\operatorname{clip}
\left(
\operatorname{round}\left(\frac{W_{ij}}{s_i}\right),
-7, 7
\right)
$$

The initial reconstructed weight matrix is:

$$
\widetilde{W}_{ij} = s_i Q_{ij}
$$

The resulting signed INT4 values are packed into bytes, with two 4-bit values stored in each byte.

The implementation uses the signed range $[-7,7]$, leaving the representable INT4 value $-8$ unused.

### Stage 2: Trigonometric Residual Reconstruction

After INT4 quantization, the difference between the original weights and their initial reconstruction is calculated:

$$
E = W - \widetilde{W}
$$

Here, $E$ represents the quantization residual.

QIQ uses a deterministic fixed trigonometric feature basis to approximate this residual.

Let the basis matrix be:

$$
B \in \mathbb{R}^{r \times n}
$$

where $r$ is the selected basis rank.

The basis is constructed using fixed cosine features:

$$
B_{kj} =
\cos(\omega_k j + \phi_k)
$$

The frequencies $\omega_k$ and phases $\phi_k$ are generated deterministically using a specified random seed. Each basis row is normalized.

The residual coefficient matrix is calculated using regularized least squares:

$$
C =
EB^T
\left(BB^T + \lambda I\right)^{-1}
$$

where $\lambda$ is a small regularization parameter.

The residual approximation is then:

$$
\widehat{E} = CB
$$

The final reconstructed weight matrix is:

$$
\boxed{
\widehat{W} = \widetilde{W} + CB
}
$$

This combines the INT4 reconstruction with the trigonometric approximation of the residual.

### Mathematical Notation

| Symbol | Description |
|---|---|
| $W$ | Original floating-point weight matrix |
| $\widetilde{W}$ | Initial INT4 reconstructed weight matrix |
| $Q$ | Quantized signed INT4 values |
| $s_i$ | Quantization scale for row $i$ |
| $E$ | Quantization residual |
| $B$ | Fixed trigonometric feature basis |
| $C$ | Residual coefficient matrix |
| $\widehat{E}$ | Approximated quantization residual |
| $\widehat{W}$ | Final reconstructed weight matrix |
| $r$ | Trigonometric basis rank |
| $\lambda$ | Regularization parameter |

### Data Representation

The current implementation stores:

| Component | Representation |
|---|---|
| Quantized weights | Packed signed INT4 |
| Row-wise scales | FP16 |
| Residual coefficients | FP16 |
| Trigonometric basis | FP16 |
| Shape and configuration metadata | Python metadata |

The implementation pads rows with an additional column when necessary to support byte-level INT4 packing. The original matrix dimensions are retained and restored during reconstruction.

**Important:** Total representation size includes the scales, coefficient matrix and basis, not just the packed INT4 values. These additional components must be included when evaluating storage efficiency.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Quantum-Inspired-Quantization-QIQ.git
cd Quantum-Inspired-Quantization-QIQ
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

### Requirements

- Python
- NumPy
- PyTorch
- Pytest

The core matrix quantization and reconstruction implementation uses NumPy. PyTorch is used for the optional QIA projection module.

---

## Quick Start

The following example demonstrates QIQ quantization and reconstruction of a floating-point weight matrix.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create a sample floating-point weight matrix
rng = np.random.default_rng(42)

W = rng.normal(
    size=(128, 256)
).astype(np.float32)

# Apply QIQ quantization
state = qiq_quantize(
    W,
    rank=8,
    seed=42
)

# Reconstruct the weight matrix
W_hat = qiq_dequantize(state)

# Calculate reconstruction error
mse = np.mean((W - W_hat) ** 2)

relative_error = (
    np.linalg.norm(W - W_hat) /
    (np.linalg.norm(W) + 1e-12)
)

print("Original shape:", W.shape)
print("Reconstructed shape:", W_hat.shape)
print("Reconstruction MSE:", mse)
print("Relative error:", relative_error)
```

### Available Functions

| Function | Description |
|---|---|
| `qiq_quantize()` | Quantizes a 2D weight matrix and creates its residual representation. |
| `qiq_dequantize()` | Reconstructs the weight matrix from its QIQ representation. |
| `pack_int4()` | Packs signed INT4 values into bytes. |
| `unpack_int4()` | Unpacks signed INT4 values from bytes. |
| `make_fixed_trigonometric_basis()` | Generates the deterministic cosine feature basis. |

---

## Optional QIA Projection Module

QIQ also includes an optional QIA projection module for neural network architectures.

The module adds a feature-based correction to an existing linear projection.

Its mathematical operation is:

$$
z = xP + \phi
$$

The trigonometric features are:

$$
\Phi(x) =
\left[
\sin(z),\cos(z)
\right]
$$

The output is calculated as:

$$
\boxed{
y = f_{\text{base}}(x) + \Phi(x)A
}
$$

where:

- $x$ is the input.
- $P$ is a fixed random projection matrix.
- $\phi$ is a fixed random phase.
- $A$ is a trainable linear readout matrix.
- $f_{\text{base}}$ is the original projection layer.

The implementation initializes the readout weights to zero, allowing the additive correction to begin at zero.

Example:

```python
import torch
import torch.nn as nn

from qiq.qia_adapter import QIAProjection

base_layer = nn.Linear(128, 256)

qiq_layer = QIAProjection(
    base_layer,
    feature_dim=8,
    seed=42
)

x = torch.randn(4, 128)

output = qiq_layer(x)

print("Output shape:", output.shape)
```

The QIA projection module is optional and is separate from the core matrix quantization and reconstruction pipeline.

---

## Repository Structure

```text
Quantum-Inspired-Quantization-QIQ/
│
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
├── .gitignore
│
├── qiq/
│   ├── __init__.py
│   ├── quantizer.py
│   ├── packing.py
│   └── qia_adapter.py
│
├── examples/
│   └── basic_quantization.py
│
├── tests/
│   └── test_qiq.py
│
└── docs/
    └── architecture.md
```

---

## Evaluation Metrics

QIQ representations can be evaluated at both the weight-reconstruction level and the model level.

Recommended metrics include:

| Category | Evaluation Metric |
|---|---|
| Reconstruction | Mean Squared Error (MSE) |
| Reconstruction | Mean Absolute Error (MAE) |
| Reconstruction | Relative Frobenius Error |
| Storage | Total representation size in bytes |
| Performance | Quantization latency |
| Performance | Reconstruction latency |
| Memory | Peak memory consumption |
| Model Evaluation | Task accuracy and other task-specific metrics |

For a fair storage comparison, include all QIQ components:

- Packed INT4 values.
- FP16 row-wise scales.
- FP16 residual coefficients.
- FP16 trigonometric basis.
- Relevant metadata and serialization overhead.

The packed INT4 payload alone does not represent the complete QIQ storage requirement.

---

## Testing

Run the example:

```bash
python examples/basic_quantization.py
```

Run the test suite:

```bash
pytest -q
```

---

## Design Scope

QIQ is a framework for low-bit weight representation and structured residual reconstruction.

Its current implementation provides:

- Matrix-level row-wise symmetric INT4 quantization.
- Signed INT4 packing and unpacking.
- Deterministic trigonometric basis generation.
- Regularized residual coefficient calculation.
- FP16 storage of scales, coefficients and basis values.
- Weight reconstruction.
- An optional PyTorch-based QIA projection module.

The current quantization API accepts a two-dimensional NumPy weight matrix. Automatic integration with complete Hugging Face models, automatic identification of model layers, and end-to-end model conversion are not included in the current implementation.

The trigonometric operations, matrix calculations and quantization procedures are classical numerical computations. QIQ does not execute quantum circuits or require quantum hardware. The term *quantum-inspired* describes the framework's design direction and should not be interpreted as evidence of quantum computation or quantum advantage.

Performance, memory-efficiency and model-quality improvements should be established through reproducible comparisons rather than assumed from the architecture.

---

## Future Development

Potential areas for extending the framework include:

- Integration with transformer architectures.
- Support for additional quantization formats and granularities.
- GPU-accelerated quantization and reconstruction.
- Configurable residual basis and rank selection.
- Optimized serialization and deployment.
- Integration with model fine-tuning workflows.
- Evaluation across larger language models and neural network architectures.

---

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

For citation information, see [CITATION.cff](CITATION.cff).

---

**Project:** Quantum-Inspired Quantization (QIQ)  
**Short Name:** QIQ  
**Version:** 0.1.0  
**License:** MIT  
**Repository:** `Quantum-Inspired-Quantization-QIQ`
