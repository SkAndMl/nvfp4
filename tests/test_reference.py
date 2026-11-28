import math

import pytest

from nvfp4.reference import (
    combine_fields,
    decode_float,
    dequantize_nvfp4,
    encode_float,
    extract_fields,
    pack_fp4,
    quantize_nvfp4,
    unpack_fp4,
)


@pytest.mark.parametrize(
    "sign, exponent, mantissa, num_exponent_bits, num_mantissa_bits, expected",
    [(1, 2, 1, 2, 1, 0b1101), (1, 9, 5, 4, 3, 0b11001101)],
)
def test_combine(
    sign, exponent, mantissa, num_exponent_bits, num_mantissa_bits, expected
):
    assert (
        combine_fields(sign, exponent, mantissa, num_exponent_bits, num_mantissa_bits)
        == expected
    )


@pytest.mark.parametrize(
    "bits, num_exponent_bits, num_mantissa_bits, sign, exponent, mantissa",
    [(0b1101, 2, 1, 1, 2, 1), (0b11001101, 4, 3, 1, 9, 5)],
)
def test_extract(bits, num_exponent_bits, num_mantissa_bits, sign, exponent, mantissa):
    assert extract_fields(bits, num_exponent_bits, num_mantissa_bits) == (
        sign,
        exponent,
        mantissa,
    )


def test_round_trip():
    for e, m in [(2, 1), (4, 3)]:
        for bits in range(1 << (1 + e + m)):
            assert combine_fields(*extract_fields(bits, e, m), e, m) == bits


@pytest.mark.parametrize(
    "bits, num_exponent_bits, num_mantissa_bits, bias, expected",
    [
        (0b0000, 2, 1, 1, 0.0),
        (0b0001, 2, 1, 1, 0.5),
        (0b1001, 2, 1, 1, -0.5),
        (0b0101, 2, 1, 1, 3.0),
        (0b1101, 2, 1, 1, -3.0),
        (0b0111, 2, 1, 1, 6.0),
        (0b00000000, 4, 3, 7, 0.0),
        (0b00000001, 4, 3, 7, 2**-9),
        (0b00000111, 4, 3, 7, 7 * 2**-9),
        (0b00001000, 4, 3, 7, 2**-6),
        (0b01001101, 4, 3, 7, 6.5),
        (0b00111000, 4, 3, 7, 1.0),
        (0b01111110, 4, 3, 7, 448.0),
    ],
)
def test_decode_float(bits, num_exponent_bits, num_mantissa_bits, bias, expected):
    assert decode_float(bits, num_exponent_bits, num_mantissa_bits, bias) == expected


@pytest.mark.parametrize(
    "x, num_exponent_bits, num_mantissa_bits, bias, expected",
    [
        (0.0, 2, 1, 1, 0b0000),
        (-0.0, 2, 1, 1, 0b1000),
        (0.5, 2, 1, 1, 0b0001),
        (-1.5, 2, 1, 1, 0b1011),
        (6.0, 2, 1, 1, 0b0111),
        (6.5, 4, 3, 7, 0b01001101),
        (2**-9, 4, 3, 7, 0b00000001),
        (2**-6, 4, 3, 7, 0b00001000),
        (448.0, 4, 3, 7, 0b01111110),
    ],
)
def test_encode_float(x, num_exponent_bits, num_mantissa_bits, bias, expected):
    assert encode_float(x, num_exponent_bits, num_mantissa_bits, bias) == expected


def test_round_trip_encode():
    for e, m, bias in [(2, 1, 1), (4, 3, 7)]:
        for bits in range(1 << (1 + e + m)):
            if e == 4 and bits in (0x7F, 0xFF):
                continue

            x = decode_float(bits, e, m, bias)
            assert encode_float(x, e, m, bias) == bits


@pytest.mark.parametrize(
    "values, expected",
    [
        ([], b""),
        ([5, 11], bytes([0xB5])),
        ([1, 2, 3, 4], bytes([0x21, 0x43])),
        ([1, 2, 3], bytes([0x21, 0x03])),
        ([15, 15], bytes([0xFF])),
        (
            list(range(16)),
            bytes(
                [
                    0x10,
                    0x32,
                    0x54,
                    0x76,
                    0x98,
                    0xBA,
                    0xDC,
                    0xFE,
                ]
            ),
        ),
    ],
)
def test_pack_unpack(values, expected):
    packed = pack_fp4(values)

    assert packed == expected
    assert len(packed) == (len(values) + 1) // 2
    assert unpack_fp4(packed, len(values)) == values


@pytest.mark.parametrize(
    "x",
    [
        [],
        [0.0] * 16,
        [6.0] * 16,
        [-6.0] * 16,
        [1.0] * 17,
        [0.0] * 16 + [6.0] * 16,
        [6.0] * 16 + [1e-10] * 16,
        list(range(-32, 32)),
    ],
)
def test_nvfp4(x):
    q = quantize_nvfp4(x)
    reconstructed = dequantize_nvfp4(q)

    assert q.num_values == len(x)
    assert len(q.packed_weights) == (len(x) + 1) // 2
    assert len(q.block_scales) == (len(x) + 15) // 16
    assert len(reconstructed) == len(x)
    assert all(math.isfinite(v) for v in reconstructed)


def test_exact_nvfp4():
    x = [6.0] * 16

    q = quantize_nvfp4(x)

    assert q.packed_weights == bytes([0x77] * 8)
    assert q.block_scales == bytes([0x7E])
    assert q.global_scale == 1 / 448

    assert dequantize_nvfp4(q) == pytest.approx(x)
