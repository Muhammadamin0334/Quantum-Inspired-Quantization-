# Quantum-Inspired-Quantization-QIQ

**QIQ — Quantum-Inspired Quantization Framework**

A modular framework for low-bit neural network weight representation, compact storage, and structured reconstruction.

**Version:** 0.1.0

---

## Overview

QIQ is a software framework designed to explore and implement efficient neural network weight representation through low-bit quantization and structured reconstruction.

Traditional low-bit quantization reduces the numerical precision of neural network weights to decrease storage requirements. However, quantization can introduce information loss that affects the accuracy of the reconstructed weights.

QIQ addresses this challenge by combining compact INT4 representation with an additional reconstruction mechanism designed to compensate for quantization error.

The framework provides a modular architecture that can be extended toward neural network optimization, model compression, and efficient AI deployment.

## Key Features

- **INT4 Weight Quantization:** Supports row-wise symmetric signed 4-bit weight representation.
- **Compact Storage:** Packs two 4-bit values into a single byte.
- **Structured Reconstruction:** Provides an additional mechanism for recovering information lost during quantization.
- **FP16 Auxiliary Parameters:** Supports half-precision storage of reconstruction parameters.
- **Configurable Architecture:** Allows users to adjust reconstruction configuration.
- **Deterministic Execution:** Supports reproducible initialization through configurable seeds.
- **Modular Design:** Separates quantization, storage, reconstruction, and adapter functionality.
- **Adapter Extension:** Includes an optional additive adapter component.
- **Python Integration:** Provides a straightforward Python interface.

## Framework Architecture

QIQ is organized around a modular weight representation pipeline.

<escape>```text
       Input Weight Matrix
                |
                v
       INT4 Quantization
                |
                v
        Compact Packing
                |
                v
      Structured Residual
         Reconstruction
                |
                v
       Reconstructed Weights
                |
                v
        Model Integration
```</escape>

### Core Components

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

- Python 3.9+
- NumPy
- PyTorch
- pytest

## Quick Start

QIQ provides a simple interface for quantizing and reconstructing weight matrices.

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Create an example weight matrix
rng = np.random.default_rng(42)

weights = rng.normal(
    0,
    0.02,
    size=(128, 256)
).astype(np.float32)

# Apply QIQ quantization
state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)

# Reconstruct the weights
reconstructed_weights = qiq_dequantize(state)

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
print("Relative error:", relative_error)
```

## Configuration

QIQ provides configurable quantization parameters.

```python
state = qiq_quantize(
    weights,
    rank=8,
    seed=42
)
```

| Parameter | Description |
|---|---|
| `weight` | Input two-dimensional weight matrix. |
| `rank` | Controls the size of the reconstruction representation. |
| `seed` | Controls deterministic initialization. |

The default configuration uses a rank of `8` and seed `42`.

Users can adjust these parameters according to their application and evaluation requirements.

## Storage Management

QIQ maintains separate components for its compact weight representation and reconstruction parameters.

The main components are:

- Packed INT4 values.
- Row-wise scaling parameters.
- Reconstruction coefficients.
- Reconstruction basis.

The total numerical array storage can be inspected directly:

```python
payload_bytes = (
    state.packed_int4.nbytes
    + state.scales.nbytes
    + state.coefficients.nbytes
    + state.basis.nbytes
)

print("INT4 storage:", state.packed_int4.nbytes)
print("Scale storage:", state.scales.nbytes)
print("Coefficient storage:", state.coefficients.nbytes)
print("Basis storage:", state.basis.nbytes)

print("Total array storage:", payload_bytes)
```

This measurement excludes Python object overhead and additional serialization metadata.

For accurate storage comparisons, all auxiliary parameters must be included.

## Framework Modules

| Module | Responsibility |
|---|---|
| `qiq.quantizer` | Weight quantization and reconstruction. |
| `qiq.packing` | INT4 packing and unpacking. |
| `qiq.qia_adapter` | Optional additive adapter functionality. |
| `examples` | Usage examples. |
| `tests` | Framework validation tests. |

## Repository Structure

<escape>```text
Quantum-Inspired-Quantization-QIQ/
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
├── requirements.txt
├── CITATION.cff
├── LICENSE
└── README.md
```</escape>

## Running QIQ

From the repository root, run the example:

```bash
PYTHONPATH=. python examples/basic_quantization.py
```

Run the framework tests:

```bash
PYTHONPATH=. pytest -q
```

## Integration Potential

QIQ is designed with modularity and extensibility in mind.

Potential integration directions include:

- Neural network weight compression.
- Transformer model optimization.
- Large language model weight representation.
- AI model storage optimization.
- Edge AI deployment.
- Resource-constrained inference environments.
- Custom neural network quantization pipelines.

The current implementation operates on supplied two-dimensional NumPy matrices. Full-model conversion, automatic layer selection, and direct integration with Hugging Face or NF4 checkpoints are not currently provided.

## Performance Evaluation

QIQ can be evaluated using several complementary metrics.

| Metric | Purpose |
|---|---|
| MSE | Measures weight reconstruction error. |
| MAE | Measures average absolute reconstruction error. |
| Relative Frobenius Error | Measures error relative to original weights. |
| Storage Size | Measures total representation size. |
| Quantization Latency | Measures quantization execution time. |
| Reconstruction Latency | Measures reconstruction execution time. |
| Peak Memory | Measures memory requirements. |
| Model Accuracy | Measures downstream task performance after integration. |

Performance comparisons should include complete storage overhead and use consistent hardware, models, datasets, and evaluation conditions.

## Design Principles

QIQ follows several core framework design principles:

**Modularity:** Independent components for quantization, representation, reconstruction, and adapters.

**Configurability:** Adjustable parameters for different weight matrices and workloads.

**Reproducibility:** Deterministic initialization through configurable seeds.

**Extensibility:** An architecture that can be expanded with additional model integrations and optimization capabilities.

**Practical Evaluation:** Support for measuring reconstruction quality, storage requirements, and execution overhead.

## Future Development

Planned development directions include:

- Full neural network model integration.
- Transformer architecture support.
- Automated layer-level quantization.
- Extended model compression workflows.
- Optimized reconstruction execution.
- Hardware-aware deployment.
- Additional adapter architectures.
- Integration with popular AI development frameworks.
- Comprehensive model-level benchmarking.

## Technical Scope

QIQ currently provides a classical numerical implementation of its quantization and reconstruction pipeline. The framework does not require quantum hardware or execute quantum circuits.

The project name describes its design direction and should not be interpreted as a claim of demonstrated quantum advantage.

The framework's performance and suitability for particular deployment environments should be established through controlled evaluation.

## License

QIQ is distributed under the MIT License.

See [LICENSE](LICENSE) for details.

## Project

**Quantum-Inspired-Quantization-QIQ**

**QIQ — A modular framework for compact neural network weight representation and structured reconstruction.**
