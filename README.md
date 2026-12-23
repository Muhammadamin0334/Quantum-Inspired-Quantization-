# QIQ — Quantum-Inspired Quantization Framework

**A Python framework for low-bit neural network weight quantization and structured reconstruction.**

QIQ provides a matrix-level approach to representing neural network weights using packed signed INT4 values and auxiliary reconstruction parameters.

The framework combines low-bit weight representation with structured reconstruction to produce an approximation of the original weight matrix. It is designed to be used with individual neural network layers and selected components of large language models (LLMs).

**Version:** 0.1.0  
**License:** MIT  
**Language:** Python

**Repository:** [github.com/Muhammadamin0334/Quantum-Inspired-Quantization-](https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-)

---

## Contents

- [Overview](#overview)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [How QIQ Works](#how-qiq-works)
- [API Reference](#api-reference)
- [PyTorch Integration](#pytorch-integration)
- [LLM Weight Integration](#llm-weight-integration)
- [Optional QIA Adapter](#optional-qia-adapter)
- [Storage and Evaluation](#storage-and-evaluation)
- [Google Colab](#google-colab)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [Current Scope and Limitations](#current-scope-and-limitations)
- [License](#license)

---

## Overview

Neural networks and large language models can contain millions or billions of parameters. Their weight matrices are commonly stored using floating-point representations, which can require substantial storage.

QIQ provides an alternative representation for individual weight matrices.

A QIQ representation contains:

| Component | Purpose |
|---|---|
| Packed INT4 values | Stores quantized weight values using four bits per value |
| Scale parameters | Preserve row-wise weight scaling information |
| Reconstruction coefficients | Store auxiliary information for reconstruction |
| Reconstruction basis | Provides the basis used to reconstruct the weight matrix |
| Metadata | Stores representation information such as the original shape and configuration |

The reconstructed matrix approximates the original matrix and can be evaluated or loaded into a conventional neural network layer.

## Features

- **Signed INT4 quantization:** Converts matrix weights into low-bit integer values.
- **Row-wise symmetric scaling:** Uses individual scaling factors for matrix rows.
- **INT4 packing:** Stores two signed four-bit values in each byte.
- **Structured reconstruction:** Uses auxiliary parameters to reconstruct information lost during quantization.
- **Configurable rank:** Allows the reconstruction rank to be selected.
- **Reproducibility:** Supports a configurable random seed.
- **Matrix-level API:** Provides NumPy-based quantization and reconstruction functions.
- **PyTorch compatibility:** Supports workflows that load reconstructed weights into PyTorch layers.
- **Optional QIA adapter:** Includes a separate PyTorch projection adapter.

## Installation

### Requirements

- Python 3.9 or newer
- NumPy 1.24 or newer
- PyTorch 2.0 or newer

### 1. Clone the repository

```bash
git clone https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-.git
```

### 2. Navigate to the project directory

```bash
cd Quantum-Inspired-Quantization-
```

### 3. Install QIQ

For normal usage:

```bash
pip install -e .
```

This installs QIQ in editable mode along with its declared runtime dependencies.

### Optional: Development installation

For development and testing, install the development extra instead:

```bash
pip install -e ".[dev]"
```

This also installs the development dependency `pytest`.

**You do not need to run both installation commands.** Use the standard installation for normal usage or the development installation when working on the package and running its tests.

---

## Quick Start

The following example demonstrates how to quantize and reconstruct a NumPy weight matrix.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Generate a sample weight matrix
rng = np.random.default_rng(42)

weights = rng.normal(
    0,
    0.02,
    size=(128, 256)
).astype(np.float32)

# Quantize the matrix
quantized_state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the matrix
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Calculate reconstruction error
mse = np.mean(
    (weights - reconstructed_weights) ** 2
)

relative_error = (
    np.linalg.norm(weights - reconstructed_weights)
    / (np.linalg.norm(weights) + 1e-12)
)

print("Original shape:", weights.shape)
print("Reconstructed shape:", reconstructed_weights.shape)
print("Reconstruction MSE:", mse)
print("Relative reconstruction error:", relative_error)
```

The returned `quantized_state` contains the information required by QIQ to reconstruct the matrix.

---

## How QIQ Works

The QIQ quantization process consists of three main stages.

### 1. Weight quantization

The input is a two-dimensional weight matrix.

QIQ applies row-wise symmetric quantization and maps the values into the signed INT4 range used by the quantizer:

\[
q \in [-7,7]
\]

Each row has its own scaling factor.

### 2. Compact representation and reconstruction data

The quantized values are packed into bytes, with two four-bit values stored in each byte.

Additional reconstruction information is stored alongside the packed INT4 values.

The reconstruction coefficients and basis are stored using FP16 representation.

### 3. Weight reconstruction

The reconstruction function combines the dequantized INT4 values with the stored auxiliary information.

The result is an approximation of the original weight matrix.

```python
quantized_state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

reconstructed_weights = qiq_dequantize(
    quantized_state
)
```

The reconstructed matrix is returned as a NumPy array. By default, its output data type is FP32.

---

## API Reference

QIQ exposes its main functions through the `qiq` package.

### `qiq_quantize()`

Quantizes an individual two-dimensional weight matrix.

```python
from qiq import qiq_quantize

quantized_state = qiq_quantize(
    weight,
    rank=8,
    seed=42
)
```

| Parameter | Description |
|---|---|
| `weight` | Input two-dimensional weight matrix |
| `rank` | Positive integer controlling the reconstruction rank |
| `seed` | Integer random seed used for reproducibility |

The input matrix uses the shape:

```text
[out_features, in_features]
```

The function converts the input values to FP32 and checks that the matrix is two-dimensional, non-empty, and finite.

### `qiq_dequantize()`

Reconstructs a weight matrix from its QIQ representation.

```python
from qiq import qiq_dequantize

reconstructed_weights = qiq_dequantize(
    quantized_state
)
```

| Parameter | Description |
|---|---|
| `state` | A `QIQQuantizedTensor` returned by `qiq_quantize()` |
| `dtype` | Output NumPy data type; defaults to `np.float32` |

### INT4 packing utilities

QIQ also exposes two utility functions:

```python
from qiq import pack_int4, unpack_int4
```

- `pack_int4(values)` packs signed INT4 values into bytes using two's-complement representation.
- `unpack_int4(packed, count)` restores the requested number of signed INT4 values.

The packing utility accepts values in the range `[-8, 7]`. The QIQ matrix quantizer itself uses `[-7, 7]`.

---

## PyTorch Integration

QIQ can be integrated into a PyTorch workflow by extracting a layer's weights, quantizing the matrix, reconstructing it, and loading the reconstructed values into a PyTorch layer.

```python
import torch
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create an example PyTorch layer
original_layer = torch.nn.Linear(
    in_features=512,
    out_features=256,
    bias=False
)

# Extract the weight matrix
weights = (
    original_layer.weight
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
)

# Apply QIQ
quantized_state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the weights
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Create a layer for the reconstructed weights
reconstructed_layer = torch.nn.Linear(
    in_features=512,
    out_features=256,
    bias=False
).to(
    device=original_layer.weight.device,
    dtype=original_layer.weight.dtype
)

# Load reconstructed weights
with torch.no_grad():
    reconstructed_layer.weight.copy_(
        torch.as_tensor(
            reconstructed_weights,
            device=original_layer.weight.device,
            dtype=original_layer.weight.dtype
        )
    )

print("QIQ PyTorch integration completed.")
```

This workflow reconstructs weights into a conventional floating-point PyTorch layer. It does not implement native INT4 inference.

---

## LLM Weight Integration

QIQ can be applied to individual weight matrices extracted from an already loaded PyTorch-based LLM.

For example, an attention projection can be selected and processed independently.

```python
import numpy as np
import torch

from qiq import qiq_quantize, qiq_dequantize

# Assume `model` is an already loaded PyTorch LLM.
# This module path is architecture-dependent.
target_layer = model.model.layers[0].self_attn.q_proj

# Extract the original weights
original_weights = (
    target_layer.weight
    .detach()
    .cpu()
    .numpy()
    .astype(np.float32)
)

# Quantize the selected weight matrix
quantized_state = qiq_quantize(
    original_weights,
    rank=8,
    seed=42
)

# Reconstruct the matrix
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Convert reconstructed weights to the layer's device and data type
new_weights = torch.as_tensor(
    reconstructed_weights,
    device=target_layer.weight.device,
    dtype=target_layer.weight.dtype
)

# Update the selected layer
with torch.no_grad():
    target_layer.weight.copy_(new_weights)

print("Selected LLM layer updated with reconstructed weights.")
```

This example demonstrates the matrix-level workflow for an individual LLM layer.

The model must already be loaded, and the selected module must expose a compatible two-dimensional weight matrix. The module path varies between model architectures.

**Current scope:** QIQ does not automatically load LLMs, select model layers, convert complete models, or provide a dedicated quantized inference engine.

---

## Optional QIA Adapter

The repository also includes a separate PyTorch component called `QIAProjection`.

It provides an additive projection adapter around an existing neural network layer.

Import it separately:

```python
import torch

from qiq.qia_adapter import QIAProjection

# Create a base layer
base_layer = torch.nn.Linear(
    in_features=512,
    out_features=256
)

# Wrap it with the optional adapter
adapted_layer = QIAProjection(
    base_layer,
    feature_dim=8,
    seed=42
)

print("QIA adapter initialized.")
```

The adapter adds a trainable correction to the base layer's output. Its correction readout is initialized to zero, so it initially produces the same output as the base layer. Training is required for the correction component to learn non-zero adjustments.

**Important:** QIA is separate from the QIQ matrix quantization and reconstruction functions. It is not automatically applied during `qiq_quantize()` or `qiq_dequantize()`.

---

## Storage and Evaluation

QIQ's representation consists of the following numerical arrays:

```python
quantized_state.packed_int4
quantized_state.scales
quantized_state.coefficients
quantized_state.basis
```

You can calculate the storage occupied by these arrays.

### Calculate QIQ storage

```python
import numpy as np

components = {
    "Packed INT4": quantized_state.packed_int4,
    "Scales": quantized_state.scales,
    "Coefficients": quantized_state.coefficients,
    "Basis": quantized_state.basis
}

for name, array in components.items():
    print(
        f"{name}: "
        f"{np.asarray(array).nbytes:,} bytes"
    )

qiq_bytes = sum(
    np.asarray(array).nbytes
    for array in components.values()
)

print("Total QIQ array storage:", qiq_bytes, "bytes")
```

### Compare with FP32 storage

```python
original_bytes = np.asarray(
    weights,
    dtype=np.float32
).nbytes

compression_ratio = original_bytes / qiq_bytes

storage_reduction = (
    1 - qiq_bytes / original_bytes
) * 100

print("Original FP32 storage:", original_bytes, "bytes")
print("QIQ array storage:", qiq_bytes, "bytes")
print("Compression ratio:", compression_ratio, "x")
print("Storage reduction:", storage_reduction, "%")
```

These figures describe the sizes of the numerical arrays, not the complete runtime memory footprint or serialized file size. They exclude Python object overhead, metadata, serialization overhead, and temporary memory used during processing.

The actual storage ratio depends on the input matrix dimensions and selected reconstruction rank. Auxiliary reconstruction data must be included when evaluating the representation.

### Reconstruction quality

The following metrics can be used to evaluate the reconstructed matrix:

```python
difference = weights - reconstructed_weights

mse = np.mean(difference ** 2)

mae = np.mean(
    np.abs(difference)
)

rmse = np.sqrt(mse)

relative_error = (
    np.linalg.norm(difference)
    / (np.linalg.norm(weights) + 1e-12)
)

maximum_error = np.max(
    np.abs(difference)
)

print("MSE:", mse)
print("MAE:", mae)
print("RMSE:", rmse)
print("Relative error:", relative_error)
print("Maximum absolute error:", maximum_error)
```

For neural networks and LLMs, reconstruction error should also be evaluated at the model level. Relevant measurements include task accuracy, language-model perplexity, generation quality, inference latency, and memory consumption.

---

## Google Colab

QIQ can be installed and used in Google Colab.

### Clone the repository

```python
!git clone https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-.git
```

### Install the framework

```python
%cd /content/Quantum-Inspired-Quantization-

!pip install -e .
```

### Import QIQ

```python
from qiq import qiq_quantize, qiq_dequantize

print("QIQ is ready to use.")
```

For development and testing in Colab, the optional development installation is:

```python
!pip install -e ".[dev]"
```

If the Colab runtime is reset, the repository directory may need to be cloned again.

---

## Testing

The repository includes tests for the core quantization and packing functionality.

For development, install the optional dependencies:

```bash
pip install -e ".[dev]"
```

Run the test suite from the repository root:

```bash
python -m pytest -q
```

The current tests cover:

- INT4 packing and unpacking.
- Invalid INT4 values and data types.
- Quantization output shape.
- Finite reconstructed values.
- Zero-valued matrices.
- Rectangular weight matrices.
- Invalid matrix dimensions.
- Invalid reconstruction rank.
- Non-finite input values.

Run the basic example:

```bash
python examples/basic_quantization.py
```

---

## Project Structure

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

### Core modules

| Module | Responsibility |
|---|---|
| `qiq/quantizer.py` | Matrix quantization and reconstruction |
| `qiq/packing.py` | Signed INT4 packing and unpacking |
| `qiq/qia_adapter.py` | Optional PyTorch projection adapter |
| `qiq/__init__.py` | Public package interface |
| `examples/basic_quantization.py` | Basic quantization example |
| `tests/test_qiq.py` | Framework tests |
| `docs/architecture.md` | Framework architecture documentation |

---

## Current Scope and Limitations

The current QIQ release provides:

- Matrix-level signed INT4 quantization.
- Packed INT4 numerical representation.
- Row-wise scaling.
- Auxiliary reconstruction parameters.
- Weight matrix reconstruction.
- Configurable reconstruction rank and seed.
- INT4 packing and unpacking utilities.
- An optional, separate PyTorch adapter.

The current release does not provide:

- Automatic whole-model quantization.
- Automatic Hugging Face model integration.
- Automatic model-layer selection.
- Dedicated native INT4 inference kernels.
- A complete low-bit model deployment pipeline.
- Guaranteed inference speed improvements.
- Guaranteed accuracy improvements across different models.

QIQ currently operates on supplied two-dimensional weight matrices through its NumPy-based quantization interface. The reconstructed weights can then be integrated into conventional PyTorch workflows.

Storage savings and reconstruction quality should be evaluated for each matrix and model configuration rather than assumed to be universal.

---

## License

QIQ is distributed under the **MIT License**.

See the [LICENSE](LICENSE) file for the full license text.

## Citation

Citation metadata is provided in `CITATION.cff`.

## Repository

**QIQ — Quantum-Inspired Quantization Framework**

Source code, examples, documentation, and updates:

[GitHub Repository](https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-)

---

**QIQ provides a modular Python interface for low-bit neural network weight representation and structured reconstruction.**
