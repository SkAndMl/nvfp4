import pytest
import torch

from nvfp4.quantization import (
    E2M1_LUT,
    E4M3_LUT,
    decode_tensor,
    dequantize_nvfp4,
    encode_tensor,
    quantize_nvfp4,
)
from nvfp4.reference import decode_e2m1, decode_e4m3, encode_e2m1, encode_e4m3


def test_tensor_encoding():
    torch.manual_seed(42)

    x = torch.randn(10000) * 10

    for lut, shift, encoder, decoder in [
        (E2M1_LUT, 3, encode_e2m1, decode_e2m1),
        (E4M3_LUT, 7, encode_e4m3, decode_e4m3),
    ]:
        expected = torch.tensor(
            [encoder(v.item()) for v in x],
            dtype=torch.uint8,
        )

        actual = encode_tensor(x, lut, shift)

        assert torch.equal(actual, expected)

        expected_decoded = torch.tensor(
            [decoder(v.item()) for v in expected],
            dtype=torch.float32,
        )

        actual_decoded = decode_tensor(actual, lut, shift)

        assert torch.equal(actual_decoded, expected_decoded)


def test_vectorized_nvfp4():
    weight = torch.full((2, 32), 6.0)

    q = quantize_nvfp4(weight)

    assert q.packed_weights.shape == (2, 2, 8)
    assert q.block_scales.shape == (2, 2, 1)

    assert q.packed_weights.dtype == torch.uint8
    assert q.block_scales.dtype == torch.uint8
    assert q.global_scale.dtype == torch.float32

    assert (q.packed_weights == 0x77).all()
    assert (q.block_scales == 0x7E).all()

    reconstructed = dequantize_nvfp4(q)

    assert reconstructed.shape == weight.shape
    torch.testing.assert_close(reconstructed, weight)


@pytest.mark.parametrize(
    "value, expected_byte, expected_scale",
    [
        (6.0, 0x77, 0x7E),
        (-6.0, 0xFF, 0x7E),
        (0.0, 0x00, 0x00),
    ],
)
def test_nvfp4_constant(value, expected_byte, expected_scale):
    weight = torch.full((2, 32), value)

    q = quantize_nvfp4(weight)

    assert (q.packed_weights == expected_byte).all()
    assert (q.block_scales == expected_scale).all()

    torch.testing.assert_close(dequantize_nvfp4(q), weight)


def test_scale_underflow():
    weight = torch.tensor([[1e8] * 16 + [100.0] * 16])

    q = quantize_nvfp4(weight)

    assert q.block_scales[0, 1, 0] == 0
    assert (q.packed_weights[0, 1] == 0).all()

    reconstructed = dequantize_nvfp4(q)

    assert (reconstructed[0, 16:] == 0).all()
