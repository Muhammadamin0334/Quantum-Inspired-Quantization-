# QIQ — Quantum-Inspired Quantization Framework

**A Python framework for low-bit neural network weight quantization and structured reconstruction.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Version](https://img.shields.io/badge/Version-0.1.0-orange)](https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-/releases)

QIQ (Quantum-Inspired Quantization) is a Python framework designed to reduce the storage requirements of neural network weights through signed INT4 quantization and structured reconstruction.

The framework combines compact weight representation with auxiliary reconstruction parameters to recover information lost during low-bit quantization.

QIQ is intended for developers working with neural networks, deep learning models, and Large Language Models (LLMs) who want to explore compact weight representations.

**Repository:** https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-

---

## 1. Why QIQ?

Modern neural networks and Large Language Models can contain millions or billions of parameters.

Storing all model weights in FP32 or FP16 requires substantial memory.

Traditional low-bit quantization reduces the number of bits used to represent weights, but quantization introduces numerical errors.

QIQ addresses this problem through a combination of:

- Signed INT4 weight quantization.
- Row-wise scaling.
- Compact weight packing.
- Auxiliary reconstruction parameters.
- Approximate weight reconstruction.

The objective is to provide a compact representation of neural network weights while retaining information that would otherwise be lost during quantization.

## 2. Key Features

| Feature | Description |
|---|---|
| INT4 Quantization | Converts weight matrices into signed INT4 values. |
| Row-Wise Scaling | Applies scaling factors independently to matrix rows. |
| Weight Packing | Stores two INT4 values in each byte. |
| Structured Reconstruction | Uses auxiliary parameters to improve weight reconstruction. |
| Weight Recovery | Reconstructs approximate floating-point weight matrices. |
| Python API | Provides simple functions for quantization and reconstruction. |
| PyTorch Compatibility | Allows reconstructed weights to be applied to PyTorch layers. |
| Optional Adapter | Includes a separate adapter extension. |

## 3. How QIQ Works

QIQ follows a quantization and reconstruction workflow.

### Stage 1 — Weight Quantization

A neural network weight matrix is converted into signed INT4 values.

The current implementation uses row-wise symmetric scaling.

### Stage 2 — Compact Representation

The quantized values are packed into bytes, with two INT4 values stored in each byte.

### Stage 3 — Auxiliary Reconstruction

Additional parameters are calculated and stored to help recover information lost during quantization.

### Stage 4 — Weight Reconstruction

The quantized representation and auxiliary parameters are used to reconstruct an approximate version of the original weight matrix.

The reconstructed matrix can then be evaluated or applied to a compatible neural network layer.

---

## 4. Installation

### Requirements

- Python 3.9 or newer
- NumPy 1.24 or newer
- PyTorch 2.0 or newer

### Clone the repository

```bash
git clone https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-.git

cd Quantum-Inspired-Quantization-
```

### Install QIQ

```bash
pip install -e .
```

To install development dependencies, including pytest:

```bash
pip install -e ".[dev]"
```

---

## 5. Quick Start — Quantize Your First Weight Matrix

The simplest way to use QIQ is to provide a two-dimensional NumPy weight matrix.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create an example weight matrix
weights = np.random.randn(128, 256).astype(np.float32)

# Quantize the matrix
quantized_state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the weights
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Evaluate reconstruction quality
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

### What happens when you run this code?

1. You provide the original floating-point weight matrix.
2. QIQ converts the matrix into a compact INT4 representation.
3. QIQ calculates and stores auxiliary reconstruction parameters.
4. The quantized state is returned.
5. You pass that state to `qiq_dequantize()`.
6. QIQ reconstructs the approximate original matrix.
7. You calculate the reconstruction error.

The result is a reconstructed weight matrix that can be compared with the original.

---

## 6. How to Use QIQ with PyTorch

QIQ can be applied to individual weight matrices extracted from existing PyTorch neural network layers.

This allows developers to use QIQ with their own neural networks without changing the model architecture.

### Example: Quantizing a PyTorch Linear Layer

```python
import torch

from qiq import qiq_quantize, qiq_dequantize

# Create an example neural network layer
layer = torch.nn.Linear(
    512,
    256,
    bias=False
)

# Extract the original weights
original_weights = (
    layer.weight.detach()
    .cpu()
    .numpy()
)

# Apply QIQ quantization
quantized_state = qiq_quantize(
    original_weights,
    rank=8,
    seed=42
)

# Reconstruct the weights
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Convert reconstructed weights to PyTorch
new_weights = torch.from_numpy(
    reconstructed_weights
).to(
    device=layer.weight.device,
    dtype=layer.weight.dtype
)

# Apply reconstructed weights
with torch.no_grad():
    layer.weight.copy_(new_weights)

print("QIQ quantization and reconstruction completed.")
print("Layer shape:", tuple(layer.weight.shape))
```

**Important:** This example replaces the layer's original weights with reconstructed weights. Preserve your original model checkpoint before doing this if you need to restore the original weights.

### Applying QIQ to an LLM

The same workflow can be used with an individual weight matrix from an LLM.

For example, if a loaded PyTorch model contains an attention projection called `q_proj`:

```python
layer = model.model.layers[0].self_attn.q_proj

original_weights = (
    layer.weight.detach()
    .cpu()
    .numpy()
)

quantized_state = qiq_quantize(
    original_weights,
    rank=8,
    seed=42
)

reconstructed_weights = qiq_dequantize(
    quantized_state
)

with torch.no_grad():
    layer.weight.copy_(
        torch.from_numpy(reconstructed_weights).to(
            device=layer.weight.device,
            dtype=layer.weight.dtype
        )
    )
```

This demonstrates how to use QIQ with an individual LLM layer.

It is not an automatic whole-model quantization process. Developers must select the layers, extract their weights, and apply the reconstructed weights themselves.

---

## 7. Configuration

QIQ currently exposes two configuration parameters.

| Parameter | Description | Default |
|---|---|---|
| `weight` | Input two-dimensional NumPy weight matrix | Required |
| `rank` | Number of auxiliary reconstruction features | 8 |
| `seed` | Random seed for reproducibility | 42 |

Example:

```python
quantized_state = qiq_quantize(
    weights,
    rank=16,
    seed=42
)
```

Different rank settings can be evaluated to understand their effect on reconstruction quality and storage requirements.

A higher rank also increases the amount of auxiliary information stored.

---

## 8. Understanding the Quantized Representation

QIQ returns a `QIQQuantizedTensor` object containing the information required for reconstruction.

The representation includes:

| Component | Purpose |
|---|---|
| `packed_int4` | Packed signed INT4 values |
| `scales` | Row-wise scaling factors |
| `coefficients` | Auxiliary reconstruction parameters |
| `basis` | Reconstruction basis |
| `original_shape` | Original matrix dimensions |
| `padded_columns` | Matrix padding information |
| `rank` | Reconstruction rank |
| `metadata` | Quantization information |

The total numerical storage must include the packed INT4 data and all auxiliary arrays.

Comparing only the packed INT4 payload against the original FP32 matrix does not represent the complete QIQ storage requirement.

---

## 9. Evaluating QIQ

QIQ can be evaluated using several metrics.

### Reconstruction Quality

- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Relative Reconstruction Error
- Maximum Absolute Error

### Storage Efficiency

- Original FP32 storage.
- Packed INT4 storage.
- Auxiliary parameter storage.
- Total quantized representation size.
- Compression ratio.
- Percentage of storage reduction.

### Model Evaluation

When QIQ is applied to neural network models, additional evaluation can include:

- Model accuracy.
- Language-model perplexity.
- Benchmark performance.
- Output reconstruction error.
- Generation quality.
- GPU memory consumption.
- Inference latency.

Performance improvements should be established through controlled comparisons against appropriate baselines.

---

## 10. Example Evaluation

An initial QIQ demonstration was conducted using a PyTorch linear layer with a weight matrix of dimensions 256 × 512.

The experiment used rank 8.

| Metric | Observed Result |
|---|---:|
| Original parameters | 131,072 |
| Original FP32 storage | 524,288 bytes |
| QIQ representation | 78,336 bytes |
| Compression ratio | 6.69× |
| Storage reduction | 85.06% |
| Weight reconstruction MSE | 0.000003247120 |
| Relative weight error | 7.059044% |
| Layer output relative error | 6.973529% |

These figures describe one illustrative experiment using a randomly initialized weight matrix. They are not guaranteed results for other matrices or models.

The experiment evaluates reconstructed FP32 weights. It does not establish native INT4 inference speed or end-to-end model performance.

---

## 11. Running Examples and Tests

### Run the basic quantization example

```bash
PYTHONPATH=. python examples/basic_quantization.py
```

### Run the test suite

```bash
pytest -q
```

The test suite covers the currently implemented quantization and packing functionality.

---

## 12. Repository Structure

```text
Quantum-Inspired-Quantization-/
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
├── docs/
│   └── architecture.md
│
├── requirements.txt
├── pyproject.toml
├── LICENSE
├── CITATION.cff
└── README.md
```

### Core Modules

| Module | Purpose |
|---|---|
| `qiq/quantizer.py` | Quantization and weight reconstruction |
| `qiq/packing.py` | Signed INT4 packing and unpacking |
| `qiq/qia_adapter.py` | Optional adapter extension |
| `qiq/__init__.py` | Public package interface |
| `examples/basic_quantization.py` | Basic usage example |
| `tests/test_qiq.py` | Automated tests |

---

## 13. Current Implementation Scope

The current QIQ release provides:

- Matrix-level signed INT4 quantization.
- Row-wise scaling.
- Packed INT4 representation.
- Auxiliary reconstruction parameters.
- Approximate weight reconstruction.
- A NumPy-based public quantization interface.
- An optional adapter extension.

The current implementation operates on individual two-dimensional weight matrices.

The following capabilities are not currently provided as automatic framework features:

- Automatic full-model quantization.
- Automatic Hugging Face model integration.
- Automatic layer selection.
- A dedicated native INT4 inference engine.
- Optimized GPU quantization and inference kernels.
- Automatic deployment pipelines.

These are possible areas for future development.

---

## 14. Future Development

Potential development directions include:

- Automated model weight extraction.
- Model-wide quantization workflows.
- Hugging Face Transformers integration.
- Additional low-bit numerical formats.
- Optimized inference operations.
- GPU acceleration.
- Evaluation across different neural network architectures.
- Improved quantization and reconstruction workflows.

---

## 15. License

QIQ is distributed under the MIT License.

See [LICENSE](LICENSE) for details.

---

## 16. Project

**QIQ — Quantum-Inspired Quantization Framework**

A Python framework focused on compact neural network weight representation, low-bit quantization, structured reconstruction, and applications in Large Language Models.

**Author:** Aamir Khan

**GitHub:** https://github.com/Muhammadamin0334/Quantum-Inspired-Quantization-

