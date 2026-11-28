from dataclasses import dataclass

import torch

from nvfp4.reference import decode_e2m1, decode_e4m3

NVFP4_BLOCK_SIZE = 16
E4M3_MAX = 448
E2M1_MAX = 6


@dataclass
class NVFP4Tensor:
    packed_weights: torch.Tensor
    block_scales: torch.Tensor
    global_scale: torch.Tensor
    original_shape: tuple[int, ...]


E2M1_LUT = torch.tensor(
    [decode_e2m1(i) for i in range(8)],
    dtype=torch.float32,
)
E4M3_LUT = torch.tensor(
    [decode_e4m3(i) for i in range(127)],
    dtype=torch.float32,
)


def encode_tensor(
    x: torch.Tensor,
    lut: torch.Tensor,
    sign_shift: int,
):
    magnitude = torch.abs(x)
    sign_bits = torch.signbit(x).to(torch.uint8)

    midpoints = (lut[:-1] + lut[1:]) / 2
    indices = torch.bucketize(magnitude, midpoints)

    is_mid = midpoints[indices.clamp(0, len(midpoints) - 1)] == magnitude
    is_odd = (indices & 1) != 0

    indices = (indices + (is_mid & is_odd).long()).to(torch.uint8)

    return (sign_bits << sign_shift) | indices


def decode_tensor(
    bits: torch.Tensor,
    lut: torch.Tensor,
    sign_shift: int,
) -> torch.Tensor:

    lut = lut.to(bits.device)

    sign_bits = bits >> sign_shift
    mask = (1 << sign_shift) - 1
    indices = (bits & mask).long()
    values = lut[indices]

    return torch.where(sign_bits.bool(), -values, values)


@torch.inference_mode()
def quantize_nvfp4(weight: torch.Tensor) -> NVFP4Tensor:

    assert weight.shape[-1] % 16 == 0

    weight = weight.float()
    original_shape = weight.shape

    blocks = weight.reshape(
        *original_shape[:-1],
        original_shape[-1] // NVFP4_BLOCK_SIZE,
        NVFP4_BLOCK_SIZE,
    )

    blocks_amax = blocks.abs().amax(dim=-1, keepdim=True)
    global_amax = blocks_amax.amax()

    global_scale = global_amax / (E4M3_MAX * E2M1_MAX)
    safe_global_scale = torch.where(global_scale == 0, 1.0, global_scale)

    block_scales = blocks_amax / (safe_global_scale * E2M1_MAX)
    block_scales = torch.where(global_scale == 0, 0.0, block_scales)

    block_scales_quantized = encode_tensor(block_scales, E4M3_LUT, 7)
    block_scales_rounded = decode_tensor(block_scales_quantized, E4M3_LUT, 7)

    scale = block_scales_rounded * global_scale
    safe_scale = torch.where(scale == 0, 1.0, scale)

    normalized = torch.where(scale == 0, 0.0, blocks / safe_scale)
    blocks_quantized = encode_tensor(normalized, E2M1_LUT, 3)

    lower, upper = (
        blocks_quantized[..., ::2].to(torch.uint8),
        blocks_quantized[..., 1::2].to(torch.uint8),
    )

    packed = upper << 4 | lower

    return NVFP4Tensor(
        packed_weights=packed,
        block_scales=block_scales_quantized,
        global_scale=global_scale,
        original_shape=original_shape,
    )


def dequantize_nvfp4(q: NVFP4Tensor) -> torch.Tensor:
    packed_weights = q.packed_weights
    lower, upper = packed_weights & 0x0F, packed_weights >> 4

    quantized = torch.stack([lower, upper], dim=-1).flatten(-2, -1)
    weights = (
        decode_tensor(quantized, E2M1_LUT, 3)
        * decode_tensor(q.block_scales, E4M3_LUT, 7)
        * q.global_scale
    )

    return weights.view(q.original_shape)


# fp4/


# reference.py
# Scalar implementation from first principles


# quantization.py
# Vectorized NVFP4 implementation


# checkpoint.py
# Model quantization, saving and loading


# evaluate.py
# Logit comparison and perplexity


# tests/
# Unit tests and correctness verification


# gpt2_nvfp4.pt
# Compressed model checkpoint


# README.md
# Implementation details and benchmark results
