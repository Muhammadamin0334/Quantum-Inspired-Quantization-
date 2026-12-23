# QIQ Framework Architecture

## Package overview

QIQ is organized into separate modules for matrix quantization,
integer packing, reconstruction, and optional neural-network adapters.

## Core components

- `qiq.packing`: signed INT4 packing and unpacking.
- `qiq.quantizer`: matrix quantization and reconstruction.
- `qiq.qia_adapter`: optional PyTorch projection adapter.
- `examples`: runnable usage example.
- `tests`: package behavior and input validation tests.

## Current interface

The quantizer accepts a two-dimensional numerical matrix and returns
a `QIQQuantizedTensor` representation.

The reconstruction function converts that representation back into
a numerical matrix.

## Scope

The current package does not automatically load or convert complete
Hugging Face models, replace model layers, or provide low-bit inference.

The optional QIA adapter is a separate component. It is not automatically
trained or applied by the matrix quantization function.

## Reproducibility

For comparisons, record:

- package version and source commit;
- input matrix shape and data type;
- quantization settings and random seed;
- complete representation storage;
- reconstruction error;
- runtime and hardware details.
