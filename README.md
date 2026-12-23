# QIQ — Quantum-Inspired Quantization Framework

**A Python framework for low-bit neural network weight quantization and structured reconstruction.**

QIQ provides tools to represent neural network weights using packed signed INT4 values and auxiliary reconstruction parameters.

The framework is designed for experimentation and integration into Python-based machine learning workflows, including individual neural network layers and selected large language model (LLM) components.

---

## 1. Overview

Neural networks can contain millions or billions of parameters. Storing their weights in full precision can require substantial memory.

QIQ provides an alternative representation that combines:

- **Packed INT4 weights:** Stores quantized weight values using four bits per value.
- **Scale parameters:** Supports reconstruction of the original weight magnitude.
- **Auxiliary reconstruction parameters:** Stores additional information used to reconstruct the quantized weights.
- **Structured reconstruction:** Reconstructs an approximation of the original weight matrix.

The framework provides functions to quantize and reconstruct weight matrices.

## 2. Main Features

- Signed INT4 weight quantization.
- Two's-complement INT4 packing and unpacking.
- Row-wise symmetric quantization.
- Auxiliary reconstruction parameters.
- Configurable reconstruction rank.
- Reproducible quantization through random seeds.
- NumPy-based weight processing.
- PyTorch layer integration through reconstructed weights.
- Storage and reconstruction error evaluation.

## 3. Installation

### Requirements

- Python 3.9 or newer
- NumPy
- PyTorch

### Clone the repository

```bash
git clone https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-.git
```

### Enter the project directory

```bash
cd Quantum-Inspired-Quantization-
```

### Install QIQ

```bash
pip install -e .
```

This installs QIQ in editable mode, allowing changes to the local package source to be reflected without reinstalling it.

## 4. Quick Start

The following example demonstrates how to quantize and reconstruct a NumPy weight matrix.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create an example weight matrix
weights = np.random.randn(256, 512).astype(np.float32)

# Apply QIQ quantization
quantized = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the weights
reconstructed = qiq_dequantize(quantized)

# Evaluate reconstruction
mse = np.mean((weights - reconstructed) ** 2)

print("Original shape:", weights.shape)
print("Reconstructed shape:", reconstructed.shape)
print("Reconstruction MSE:", mse)
```

## 5. Understanding the Workflow

The QIQ workflow consists of three main operations.

### Stage 1: Weight Quantization

The input weight matrix is quantized using row-wise symmetric INT4 quantization.

The resulting quantized values are represented using signed four-bit integers.

### Stage 2: Compact Representation

The framework stores the quantized values in packed form alongside scale parameters and auxiliary reconstruction parameters.

Two signed INT4 values are stored per byte.

### Stage 3: Weight Reconstruction

The framework reconstructs an approximation of the original weight matrix using the stored representation.

```python
quantized = qiq_quantize(weights, rank=8, seed=42)

reconstructed = qiq_dequantize(quantized)
```

The reconstructed matrix can then be used in a conventional machine learning workflow.

## 6. Configuration

The main quantization function supports configurable reconstruction rank and random seed.

```python
quantized = qiq_quantize(
    weights,
    rank=8,
    seed=42
)
```

| Parameter | Description |
|---|---|
| `weights` | Input weight matrix |
| `rank` | Reconstruction rank |
| `seed` | Random seed for reproducibility |

The selected rank affects the size of the auxiliary reconstruction representation.

## 7. PyTorch Integration

QIQ can be used with PyTorch layers by extracting their weights, applying quantization, reconstructing the weights, and loading the reconstructed values into a layer.

```python
import torch
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create a PyTorch layer
layer = torch.nn.Linear(
    512,
    256,
    bias=False
)

# Extract weights
weights = (
    layer.weight
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
)

# Quantize weights
quantized = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct weights
reconstructed = qiq_dequantize(quantized)

# Create a new layer
new_layer = torch.nn.Linear(
    512,
    256,
    bias=False
)

# Load reconstructed weights
with torch.no_grad():
    new_layer.weight.copy_(
        torch.from_numpy(
            np.asarray(reconstructed, dtype=np.float32)
        )
    )

print("QIQ PyTorch integration completed.")
```

**Important:** This example reconstructs the weights into a conventional floating-point PyTorch layer. It does not demonstrate native INT4 inference.

## 8. Using QIQ with Large Language Models

QIQ can be applied to individual weight matrices extracted from large language models.

For example, a transformer attention projection can be processed separately.

```python
# Example: extracting a projection matrix
weights = (
    model.model.layers[0]
    .self_attn.q_proj.weight
    .detach()
    .cpu()
    .numpy()
)

# Quantize the selected matrix
quantized = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the matrix
reconstructed = qiq_dequantize(quantized)
```

The reconstructed matrix can subsequently be evaluated or loaded into the corresponding model layer.

This is an individual-layer workflow. Automatic conversion of an entire Hugging Face model is not currently provided.

## 9. Evaluating Results

You can evaluate the quality of reconstruction using standard numerical metrics.

```python
difference = weights - reconstructed

mse = np.mean(difference ** 2)
mae = np.mean(np.abs(difference))
rmse = np.sqrt(mse)

relative_error = (
    np.linalg.norm(difference)
    / (np.linalg.norm(weights) + 1e-12)
)

print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("Relative error:", relative_error)
```

These metrics help evaluate how closely the reconstructed weights represent the original matrix.

## 10. Storage Evaluation

The QIQ representation consists of four main components:

1. Packed INT4 values.
2. Scale parameters.
3. Auxiliary reconstruction coefficients.
4. Reconstruction basis.

You can calculate the storage occupied by these arrays:

```python
components = {
    "Packed INT4": quantized.packed_int4,
    "Scales": quantized.scales,
    "Coefficients": quantized.coefficients,
    "Basis": quantized.basis
}

total_bytes = sum(
    np.asarray(array).nbytes
    for array in components.values()
)

print("QIQ storage:", total_bytes, "bytes")
```

To compare against FP32 storage:

```python
original_bytes = weights.nbytes

compression_ratio = original_bytes / total_bytes

storage_reduction = (
    1 - total_bytes / original_bytes
) * 100

print("Compression ratio:", compression_ratio)
print("Storage reduction:", storage_reduction, "%")
```

These calculations measure the storage occupied by the numerical arrays. They exclude Python object overhead, metadata, serialization overhead, and other runtime memory costs.

## 11. Google Colab Usage

QIQ can also be used in Google Colab.

Clone the repository:

```python
!git clone https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-.git
```

Install the package:

```python
%cd /content/Quantum-Inspired-Quantization-
!pip install -e .
```

Import the framework:

```python
from qiq import qiq_quantize, qiq_dequantize

print("QIQ is ready.")
```

If the Colab runtime is reset, the repository may need to be cloned again.

## 12. Repository Structure

```text
Quantum-Inspired-Quantization-/
│
├── qiq/
│   ├── __init__.py
│   ├── packing.py
│   ├── quantizer.py
│   └── qia_adapter.py
│
├── examples/
│   └── basic_quantization.py
│
├── tests/
│   └── test_qiq.py
│
├── docs/
│   └── architecture.md
│
├── CITATION.cff
├── LICENSE
├── README.md
├── pyproject.toml
└── requirements.txt
```

## 13. Testing

Install pytest if it is not already available:

```bash
pip install pytest
```

Run the test suite from the repository root:

```bash
python -m pytest
```

The tests cover INT4 packing and unpacking, output shape, finite reconstructed values, zero matrices, and rectangular matrices.

## 14. Current Scope

QIQ currently provides:

- Weight matrix quantization.
- Packed signed INT4 representation.
- Auxiliary reconstruction data.
- Weight reconstruction.
- Numerical reconstruction evaluation.
- Individual PyTorch layer integration.

The current package does not provide:

- Automatic full-model conversion.
- Native INT4 inference kernels.
- Automatic GPU acceleration of quantization.
- Automatic Hugging Face model integration.
- Guaranteed inference speed improvements.
- Guaranteed accuracy improvements across different models.

These capabilities should be evaluated or implemented separately before being described as supported features.

## 15. License

This project is distributed under the MIT License.

See [LICENSE](LICENSE) for details.

## 16. Contributing

Contributions, suggestions, bug reports, and improvements are welcome.

Please open an issue or submit a pull request through the GitHub repository.

## 17. Repository

**GitHub:** https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-

**Framework:** QIQ — Quantum-Inspired Quantization Framework

**Version:** 0.1.0

---

QIQ provides a Python-based framework for compact neural network weight representation and structured reconstruction.
