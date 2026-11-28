import math
from dataclasses import dataclass

NVFP4_BLOCK_SIZE = 16
E4M3_MAX = 448
E2M1_MAX = 6


def amax(x: list[float]) -> float:
    return max(abs(val) for val in x)


def rtne(
    x: float,
    num_mantissa_bits: int,
    bias: int,
    max_val: float,
) -> float:
    if x == 0:
        return x

    magnitude = min(abs(x), max_val)

    e = max(
        math.floor(math.log2(magnitude)),
        1 - bias,
    )

    ulp = 2 ** (e - num_mantissa_bits)
    rounded = round(magnitude / ulp) * ulp
    rounded = min(rounded, max_val)

    return math.copysign(rounded, x)


def combine_fields(
    sign: int,
    exponent: int,
    mantissa: int,
    num_exponent_bits: int,
    num_mantissa_bits: int,
) -> int:

    return (
        sign << (num_exponent_bits + num_mantissa_bits)
        | exponent << num_mantissa_bits
        | mantissa
    )


def extract_fields(
    bits: int,
    num_exponent_bits: int,
    num_mantissa_bits: int,
) -> tuple[int, int, int]:
    total_bits = 1 + num_exponent_bits + num_mantissa_bits

    sign = bits >> (total_bits - 1)
    exponent = (bits >> num_mantissa_bits) & ((1 << num_exponent_bits) - 1)
    mantissa = bits & ((1 << num_mantissa_bits) - 1)

    return sign, exponent, mantissa


def decode_float(
    bits: int,
    num_exponent_bits: int,
    num_mantissa_bits: int,
    bias: int,
) -> float:

    sign, exponent, mantissa = extract_fields(
        bits, num_exponent_bits, num_mantissa_bits
    )

    return (
        ((-1) ** sign)
        * (2 ** ((exponent if exponent != 0 else 1) - bias))
        * ((1 if exponent != 0 else 0) + mantissa / 2**num_mantissa_bits)
    )


def decode_e4m3(bits: int):
    return decode_float(bits, 4, 3, 7)


def decode_e2m1(bits: int):
    return decode_float(bits, 2, 1, 1)


def encode_float(
    x: float,
    num_exponent_bits: int,
    num_mantissa_bits: int,
    bias: int,
) -> int:

    sign = int(math.copysign(1.0, x) < 0)
    magnitude = abs(x)

    min_normal = 2 ** (1 - bias)

    if magnitude < min_normal:
        exponent = 0
        mantissa = int(magnitude / (2 ** (1 - bias)) * (2**num_mantissa_bits))
    else:
        e = math.floor(math.log2(magnitude))
        mantissa = int(((magnitude / 2**e) - 1) * 2**num_mantissa_bits)
        exponent = e + bias

    return combine_fields(
        sign, exponent, mantissa, num_exponent_bits, num_mantissa_bits
    )


def encode_e4m3(x: float):
    return encode_float(rtne(x, 3, 7, E4M3_MAX), 4, 3, 7)


def encode_e2m1(x: float):
    return encode_float(rtne(x, 1, 1, E2M1_MAX), 2, 1, 1)


def pack_fp4(values: list[int]) -> bytes:
    packed_values = []
    for i in range(0, len(values), 2):
        packed = values[i]
        if i + 1 < len(values):
            packed = values[i + 1] << 4 | packed

        packed_values.append(packed)

    return bytes(packed_values)


def unpack_fp4(
    packed: bytes,
    num_values: int,
) -> list[int]:
    values = [0 for _ in range(num_values)]
    values_idx = 0

    for i in range(len(packed)):
        if values_idx == num_values:
            break

        packed_value = packed[i]
        values[values_idx] = packed_value & 0b1111
        values_idx += 1
        if values_idx == num_values:
            break

        values[values_idx] = packed_value >> 4
        values_idx += 1

    return values


@dataclass
class NVFP4Tensor:
    packed_weights: bytes
    block_scales: bytes
    global_scale: float
    num_values: int


def quantize_nvfp4(x: list[float]) -> NVFP4Tensor:

    if len(x) == 0:
        return NVFP4Tensor(
            packed_weights=b"",
            block_scales=b"",
            global_scale=0.0,
            num_values=0,
        )

    block_scales = []
    x_e2m1 = []

    global_scale = amax(x) / (E4M3_MAX * E2M1_MAX)

    if global_scale == 0:
        return NVFP4Tensor(
            packed_weights=pack_fp4([0] * len(x)),
            block_scales=bytes(
                [0 for _ in range((len(x) + NVFP4_BLOCK_SIZE - 1) // NVFP4_BLOCK_SIZE)]
            ),
            global_scale=0,
            num_values=len(x),
        )

    for block_start in range(0, len(x), NVFP4_BLOCK_SIZE):
        block = x[block_start : block_start + NVFP4_BLOCK_SIZE]

        block_scale = amax(block) / (global_scale * E2M1_MAX)
        block_scale_rounded = rtne(block_scale, 3, 7, E4M3_MAX)
        block_scales.append(encode_e4m3(block_scale_rounded))

        if block_scale_rounded == 0:
            x_e2m1.extend(encode_e2m1(0) for _ in range(len(block)))
            continue

        x_e2m1.extend(
            encode_e2m1(val / (global_scale * block_scale_rounded)) for val in block
        )

    return NVFP4Tensor(
        packed_weights=pack_fp4(x_e2m1),
        block_scales=bytes(block_scales),
        global_scale=global_scale,
        num_values=len(x),
    )


def dequantize_nvfp4(q: NVFP4Tensor) -> list[float]:
    x = unpack_fp4(q.packed_weights, q.num_values)

    block_scales = [decode_e4m3(scale) for scale in q.block_scales]

    for i in range(q.num_values):
        x[i] = decode_e2m1(x[i]) * block_scales[i // NVFP4_BLOCK_SIZE] * q.global_scale

    return x
