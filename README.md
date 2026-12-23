# Quantum-Inspired-Quantization-QIQ

# QIQ — Quantum-Inspired Quantization Framework

**A framework for compact low-bit quantization and reconstruction of neural network weights, with a focus on Large Language Models (LLMs).**

QIQ is designed to reduce the numerical storage requirements of neural network weights through signed INT4 quantization and structured reconstruction.

The framework combines compact weight representation with auxiliary correction parameters to recover information lost during low-bit quantization.

Its intended application includes the quantization of large language models, where reducing the storage requirements of model weights is important for efficient deployment and experimentation.

---

## Overview

Large Language Models contain millions or billions of parameters. Storing their weights in full-precision formats can require substantial memory.

QIQ addresses this challenge by providing a structured approach to weight quantization.

Instead of storing every weight in its original precision, QIQ:

1. Converts weight matrices into signed INT4 representations.
2. Packs quantized values into a compact byte representation.
3. Stores auxiliary parameters for structured reconstruction.
4. Reconstructs weight matrices using the quantized values and correction information.

This provides a framework for exploring compact representations of neural network and LLM weights.

## Key Features

- **INT4 Weight Quantization:** Converts weight matrices into signed 4-bit integer representations.
- **Row-Wise Scaling:** Uses individual scaling factors for matrix rows.
- **Compact Storage:** Packs two signed INT4 values into each byte.
- **Structured Reconstruction:** Uses auxiliary parameters to compensate for quantization information loss.
- **Weight Recovery:** Reconstructs approximate weight matrices from their compact representations.
- **Optional Adapter Extension:** Provides an additive correction component for existing neural network layers.
- **Python Integration:** Provides a straightforward Python interface for quantization and reconstruction.

## How QIQ Works

QIQ follows a four-stage weight quantization and reconstruction process.

### Stage 1: Weight Quantization

The input weight matrix is converted into signed INT4 values.

Row-wise scaling is applied to map the original floating-point values into the supported integer range.

### Stage 2: Compact Representation

The quantized values are packed into bytes, with two 4-bit values stored in each byte.

This creates a compact representation of the quantized matrix.

### Stage 3: Structured Reconstruction

QIQ calculates auxiliary parameters that capture information lost during the initial quantization.

These parameters are stored alongside the packed INT4 representation.

### Stage 4: Weight Reconstruction

The original approximate weight matrix is reconstructed by combining the dequantized INT4 values with the stored correction information.

The result is an approximation of the original weight matrix.

## Core Components

**1. Weight Quantization**

Converts input weight matrices into signed INT4 representations using row-wise scaling.

**2. Compact Representation**

Packs quantized values into bytes to provide an efficient numerical storage format.

**3. Structured Reconstruction**

Uses a compact set of auxiliary parameters to estimate and compensate for information lost during quantization.

**4. Weight Reconstruction**

Combines the quantized representation with the estimated correction to produce reconstructed weight matrices.

**5. Adapter Extension**

Provides an optional adapter component that applies an additive correction to an existing neural network layer.

---

## Using QIQ to Quantize LLMs

QIQ is designed with Large Language Model weight quantization as an important application.

LLMs contain large weight matrices in their attention and feed-forward layers. These matrices can be processed individually using QIQ.

A practical integration workflow is:

1. Load an LLM using a compatible model-loading framework.
2. Identify a weight matrix from a model layer, such as an attention projection or feed-forward projection.
3. Extract the layer's weight matrix as a NumPy array.
4. Pass the matrix to QIQ for quantization.
5. Store the resulting quantized representation and auxiliary parameters.
6. Reconstruct the weight matrix when required.
7. Convert the reconstructed matrix back into the format expected by the model layer.
8. Evaluate the resulting model to measure its performance and accuracy.

### Example: Quantizing an LLM Weight Matrix

The following example demonstrates the QIQ workflow using a sample weight matrix. The same interface can be applied to an extracted LLM weight matrix.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Example weight matrix
# Replace this with an extracted LLM layer weight matrix.
rng = np.random.default_rng(42)

weights = rng.normal(
    0,
    0.02,
    size=(128, 256)
).astype(np.float32)

# Quantize the weight matrix
quantized_state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the weight matrix
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Evaluate reconstruction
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

### Applying QIQ to an Existing LLM Layer

For example, an LLM attention projection may contain a weight matrix that can be extracted and passed to QIQ.

```python
import numpy as np
import torch

from qiq import qiq_quantize, qiq_dequantize

# Assume model is an already loaded PyTorch LLM.
# Select an existing linear layer.
layer = model.model.layers[0].self_attn.q_proj

# Extract its weight matrix
original_weights = (
    layer.weight.detach()
    .cpu()
    .numpy()
)

# Quantize the matrix
quantized_state = qiq_quantize(
    original_weights,
    rank=8,
    seed=42
)

# Reconstruct the matrix
reconstructed_weights = qiq_dequantize(
    quantized_state
)

# Convert back to the original layer's device and dtype
new_weights = torch.from_numpy(
    reconstructed_weights
).to(
    device=layer.weight.device,
    dtype=layer.weight.dtype
)

# Apply reconstructed weights
with torch.no_grad():
    layer.weight.copy_(new_weights)

print("LLM layer weight reconstruction completed.")
```

This example demonstrates how QIQ can be applied to an individual PyTorch linear layer. It is not an automatic whole-model quantization pipeline.

**Current implementation scope:** QIQ currently accepts individual two-dimensional NumPy weight matrices. Automatic LLM loading, model-wide layer selection, direct Hugging Face integration, and end-to-end quantized inference are not yet included.

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Quantum-Inspired-Quantization-QIQ.git

cd Quantum-Inspired-Quantization-QIQ
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick Start

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create a sample weight matrix
weights = np.random.randn(128, 256).astype(np.float32)

# Quantization
state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruction
reconstructed = qiq_dequantize(state)

# Compare original and reconstructed weights
mse = np.mean((weights - reconstructed) ** 2)

print("Original shape:", weights.shape)
print("Reconstructed shape:", reconstructed.shape)
print("MSE:", mse)
```

## Configuration

QIQ exposes configuration parameters through its quantization interface.

| Parameter | Description |
|---|---|
| `weights` | Input two-dimensional NumPy weight matrix |
| `rank` | Number of auxiliary reconstruction features |
| `seed` | Random seed used for reproducibility |

Example:

```python
state = qiq_quantize(
    weights,
    rank=16,
    seed=42
)
```

## Storage Management

QIQ stores its quantized representation using:

- Packed signed INT4 values.
- Row-wise scaling factors.
- Auxiliary reconstruction coefficients.
- A fixed reconstruction basis.
- Original matrix shape and associated metadata.

The packed INT4 payload uses two values per byte. Auxiliary parameters are stored separately.

The total storage requirement therefore includes both the packed values and the additional reconstruction information.

## Framework Modules

| Module | Purpose |
|---|---|
| `qiq/quantizer.py` | Weight quantization and reconstruction |
| `qiq/packing.py` | INT4 packing and unpacking |
| `qiq/qia_adapter.py` | Optional adapter extension |
| `qiq/__init__.py` | Public framework interface |
| `examples/basic_quantization.py` | Basic usage example |
| `tests/test_qiq.py` | Framework tests |

## Repository Structure

```text
Quantum-Inspired-Quantization-QIQ/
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
├── LICENSE
├── CITATION.cff
└── README.md
```

## Running QIQ

Run the basic example:

```bash
PYTHONPATH=. python examples/basic_quantization.py
```

Run the test suite:

```bash
PYTHONPATH=. pytest -q
```

## Performance Evaluation

QIQ can be evaluated using several metrics:

- **Mean Squared Error (MSE):** Measures the difference between original and reconstructed weights.
- **Relative Reconstruction Error:** Measures reconstruction error relative to the original matrix.
- **Storage Size:** Measures the total storage required by the quantized representation and auxiliary parameters.
- **Model Accuracy:** Evaluates the effect of reconstructed weights on the original model's task performance.
- **Inference Performance:** Measures execution speed and memory requirements after integration into an inference pipeline.

For LLM evaluation, useful tests include language-model perplexity, benchmark accuracy, generation quality, GPU memory usage, and inference latency.

Actual performance should be measured against appropriate baselines before making claims about improvements.

## Design Principles

QIQ is built around the following principles:

- Compact numerical representation.
- Low-bit weight quantization.
- Structured reconstruction.
- Modular architecture.
- Reproducible quantization.
- Extensibility for neural network and LLM applications.

## Future Development

Potential development directions include:

- Automated LLM weight extraction and quantization.
- Integration with Hugging Face Transformers.
- Model-wide quantization workflows.
- Optimized quantized inference.
- GPU-accelerated operations.
- Additional low-bit numerical formats.
- Evaluation across different LLM architectures.

These are potential extensions and should not be interpreted as features already implemented.

## Technical Scope

The current QIQ release provides matrix-level quantization and reconstruction through a NumPy-based interface.

It provides the foundation for applying its quantization process to individual neural network and LLM weight matrices.

It does not currently provide a complete model conversion system or a dedicated INT4 inference engine.

## License

QIQ is released under the MIT License.

See the `LICENSE` file for details.

## Project

**QIQ — Quantum-Inspired Quantization Framework**

A framework focused on compact neural network weight representation, structured reconstruction, and LLM quantization.

GitHub: https://github.com/YOUR_USERNAME/Quantum-Inspired-Quantization-QIQ
