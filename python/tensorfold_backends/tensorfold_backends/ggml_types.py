"""GGUF type ids this MPS path can name. Dequant lives in gguf_dequant."""

from .errors import FullPrecisionRefused, UnsupportedDtype

F32 = 0
F16 = 1
Q4_0 = 2
Q4_1 = 3
Q5_0 = 6
Q5_1 = 7
Q8_0 = 8
Q8_1 = 9
Q2_K = 10
Q3_K = 11
Q4_K = 12
Q5_K = 13
Q6_K = 14
Q8_K = 15
IQ2_XXS = 16
IQ2_XS = 17
IQ3_XXS = 18
IQ1_S = 19
IQ4_NL = 20
IQ3_S = 21
IQ2_S = 22
IQ4_XS = 23
F64 = 28
IQ1_M = 29
BF16 = 30
TQ1_0 = 34
TQ2_0 = 35

# block length, bytes per block. F32 and F16 are one element.
TYPE_SIZE = {
    F32: (1, 4),
    F16: (1, 2),
    Q4_0: (32, 18),
    Q4_1: (32, 20),
    Q5_0: (32, 22),
    Q5_1: (32, 24),
    Q8_0: (32, 34),
    Q2_K: (256, 84),
    Q3_K: (256, 110),
    Q4_K: (256, 144),
    Q5_K: (256, 176),
    Q6_K: (256, 210),
}

NAMES = {
    F32: "F32", F16: "F16", Q4_0: "Q4_0", Q4_1: "Q4_1", Q5_0: "Q5_0", Q5_1: "Q5_1",
    Q8_0: "Q8_0", Q8_1: "Q8_1", Q2_K: "Q2_K", Q3_K: "Q3_K", Q4_K: "Q4_K", Q5_K: "Q5_K",
    Q6_K: "Q6_K", Q8_K: "Q8_K", IQ2_XXS: "IQ2_XXS", IQ2_XS: "IQ2_XS", IQ3_XXS: "IQ3_XXS",
    IQ1_S: "IQ1_S", IQ4_NL: "IQ4_NL", IQ3_S: "IQ3_S", IQ2_S: "IQ2_S", IQ4_XS: "IQ4_XS",
    F64: "F64", IQ1_M: "IQ1_M", BF16: "BF16", TQ1_0: "TQ1_0", TQ2_0: "TQ2_0",
}

# Lecore GGUF companions map 2/3/4/8-bit affine onto these K-quants, plus the legacy Q4/Q5/Q8 rows.
DEQUANT = {Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K}
ROW_FLOAT = {F32, F16}


def type_name(ggml_type):
    """Human-readable GGUF type, or the numeric id when this table does not name it."""
    return NAMES.get(ggml_type, f"type {ggml_type}")


def tensor_nbytes(ggml_type, n_elements):
    """Byte length of one quantized tensor, or UnsupportedDtype if the type is unknown."""
    if ggml_type not in TYPE_SIZE:
        raise UnsupportedDtype(f"GGUF {type_name(ggml_type)} has no size in this dequant table")
    block, size = TYPE_SIZE[ggml_type]
    if n_elements % block:
        raise UnsupportedDtype(
            f"GGUF {type_name(ggml_type)} row length {n_elements} is not a multiple of {block}"
        )
    return (n_elements // block) * size


def refuse_storage(ggml_type, ndim, tensor_name):
    """Refuse BF16, FP8-style names, full-precision matrices, and quants this path does not expand."""
    label = type_name(ggml_type)
    if ggml_type == BF16 or "BF16" in label:
        raise FullPrecisionRefused(f"{tensor_name}: BF16 is not a path on this backend")
    if ggml_type in (F64,) or (ndim >= 2 and ggml_type in ROW_FLOAT):
        raise FullPrecisionRefused(
            f"{tensor_name}: {label} weights are full precision; this backend loads quantized tensors only"
        )
    if ggml_type in DEQUANT or (ndim == 1 and ggml_type in ROW_FLOAT):
        return
    raise UnsupportedDtype(
        f"{tensor_name}: GGUF {label} is not dequantized here "
        "(Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q4_0, Q5_0, Q8_0, and 1D F16/F32 norms)"
    )
