"""QIQ: Quantum-Inspired Quantization Framework."""

from .packing import pack_int4, unpack_int4
from .quantizer import (
    QIQQuantizedTensor,
    qiq_quantize,
    qiq_dequantize,
)

__version__ = "0.1.0"

__all__ = [
    "QIQQuantizedTensor",
    "qiq_quantize",
    "qiq_dequantize",
    "pack_int4",
    "unpack_int4",
]
