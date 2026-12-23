# Quantum-Inspired-Quantization-QIQ

### QIQ — Quantum-Inspired Quantization

**An experimental approach to low-bit neural network quantization using structured feature representations and residual reconstruction.**

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Research%20Prototype-orange)]()

---

## 1. Introduction

Modern deep learning models contain millions or billions of parameters, resulting in substantial memory and computational requirements.

Traditional quantization methods, such as INT8 and INT4, reduce model storage by representing weights using fewer bits. However, aggressive quantization can introduce reconstruction errors that may affect model performance.

**Quantum-Inspired-Quantization (QIQ)** is an experimental research project investigating whether structured trigonometric feature representations can help reconstruct information lost during low-bit weight quantization.

The current implementation combines:

- Row-wise symmetric INT4 quantization.
- Packed 4-bit weight representation.
- Fixed trigonometric feature basis.
- FP16 residual coefficients.
- Residual-based weight reconstruction.

The objective is to investigate the trade-off between quantization precision, reconstruction quality, storage requirements, and computational cost.

## 2. Proposed Architecture

QIQ follows a two-stage approach.

### Stage 1: Low-Bit Quantization

A weight matrix is quantized using row-wise symmetric signed INT4 quantization.

For each row:

\[
s_i = \frac{\max_j |W_{ij}|}{7}
\]

The quantized weights are:

\[
Q_{ij} =
\operatorname{clip}
\left(
\operatorname{round}(W_{ij}/s_i),-7,7
\right)
\]

The resulting INT4 values are packed into bytes, with two values stored per byte.

### Stage 2: Residual Reconstruction

The difference between the original weights and their INT4 reconstruction is calculated:

\[
E = W-\widetilde W
\]

A fixed trigonometric feature basis is then used to approximate the residual:

\[
\widehat E = CB
\]

The reconstructed weights are:

\[
\boxed{\widehat W = \widetilde W + CB}
\]

Where:

- \(W\): Original weight matrix.
- \(\widetilde W\): INT4 reconstructed weight matrix.
- \(E\): Quantization residual.
- \(B\): Fixed trigonometric feature basis.
- \(C\): Residual coefficient matrix.
- \(\widehat W\): Final reconstructed weight matrix.

The residual coefficients and basis are stored in FP16 in the current reference implementation.

## 3. Key Components

| Component | Description |
|---|---|
| INT4 Quantization | Row-wise symmetric weight quantization |
| INT4 Packing | Two signed 4-bit values per byte |
| Trigonometric Basis | Fixed cosine feature representation |
| Residual Coefficients | FP16 representation |
| Reconstruction | INT4 weights plus reconstructed residual |

## 4. Repository Structure

```text
Quantum-Inspired-Quantization-QIQ/
│
├── README.md
├── LICENSE
├── requirements.txt
├── CITATION.cff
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

## 5. Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Quantum-Inspired-Quantization-QIQ.git

cd Quantum-Inspired-Quantization-QIQ
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 6. Quick Start

Import the QIQ quantization and reconstruction functions:

```python
import numpy as np

from qiq import qiq_quantize, qiq_dequantize

# Generate an example weight matrix
rng = np.random.default_rng(42)

W = rng.normal(
    0, 0.02, size=(128, 256)
).astype(np.float32)

# Quantize
qiq_state = qiq_quantize(
    W,
    rank=8,
    seed=42
)

# Reconstruct
W_reconstructed = qiq_dequantize(qiq_state)

# Calculate reconstruction error
mse = np.mean(
    (W - W_reconstructed) ** 2
)

print("Reconstruction MSE:", mse)
```

## 7. Run Experiments

Run the basic example:

```bash
python examples/basic_quantization.py
```

Run unit tests:

```bash
pytest -q
```

## 8. Research and Evaluation

QIQ is intended to be evaluated against conventional quantization methods.

Recommended evaluation metrics include:

- Mean Squared Error (MSE).
- Mean Absolute Error (MAE).
- Relative reconstruction error.
- Total serialized storage.
- Quantization latency.
- Reconstruction latency.
- Peak memory consumption.
- Downstream model accuracy.

All comparisons should include auxiliary storage, including scales, basis vectors, and residual coefficients.

Model-level evaluation should use identical model checkpoints, datasets, and evaluation conditions across competing methods.

**Experimental results will be added after reproducible benchmarking and validation.**

## 9. Research Scope and Limitations

QIQ is currently a research prototype.

The implementation uses classical numerical operations, including trigonometric features, linear algebra, and INT4 packing. It does not execute quantum circuits or require quantum hardware.

The term Quantum-Inspired describes the research direction and project name; a precise mathematical justification for any quantum-inspired connection remains part of the research development.

The current implementation does not establish:

- Quantum computational advantage.
- General superiority over conventional INT4 quantization.
- Guaranteed reductions in end-to-end model memory or inference latency.
- Improved downstream model accuracy.

These claims require independent experimental validation.

## 10. Future Research Directions

Planned research and development directions include:

1. Advanced quantum-inspired feature representations.
2. Reservoir-based residual reconstruction.
3. Integration with large language models.
4. Qwen model quantization experiments.
5. Comparison against INT4, INT8, GPTQ and AWQ.
6. Evaluation of memory efficiency and inference performance.
7. GPU-accelerated quantization and reconstruction.
8. Reproducible model-level benchmarking.

## 11. Contributing

Researchers and developers interested in quantization, efficient deep learning, reservoir computing, and quantum-inspired machine learning are welcome to explore the project.

Contributions, reproducibility studies, bug reports, and research discussions are welcome.

## 12. License

This project is released under the MIT License. See the [LICENSE](LICENSE) file.

## 13. Citation

If you use this project in your research, please cite the GitHub repository.

A formal research publication and DOI can be added when available.

---

**Project:** Quantum-Inspired-Quantization-QIQ  
**Short Name:** QIQ  
**Category:** AI | Deep Learning | Neural Network Quantization | Quantum-Inspired Computing  
**Status:** Experimental Research Prototype
