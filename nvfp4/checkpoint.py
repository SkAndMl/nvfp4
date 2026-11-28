from pathlib import Path

import torch
from transformers import GPT2Config, GPT2LMHeadModel
from transformers.pytorch_utils import Conv1D

from nvfp4.quantization import NVFP4Tensor, dequantize_nvfp4, quantize_nvfp4


@torch.inference_mode()
def quantize_gpt2(model: GPT2LMHeadModel) -> dict:
    checkpoint = {
        "config": model.config.to_dict(),
        "quantized_weights": {},
        "unquantized_weights": {},
    }

    for name, module in model.named_modules():
        if not isinstance(module, Conv1D):
            continue

        weight_name = f"{name}.weight"
        weight = module.weight.T.contiguous()

        q = quantize_nvfp4(weight)

        checkpoint["quantized_weights"][weight_name] = {
            "global_scale": q.global_scale,
            "block_scales": q.block_scales,
            "packed_weights": q.packed_weights,
            "original_shape": q.original_shape,
        }

    for name, param in model.named_parameters():
        if name in checkpoint["quantized_weights"]:
            continue

        if param.is_floating_point():
            param = param.half()

        checkpoint["unquantized_weights"][name] = param

    if model.config.tie_word_embeddings:
        checkpoint["unquantized_weights"]["lm_head.weight"] = checkpoint[
            "unquantized_weights"
        ]["transformer.wte.weight"]

    return checkpoint


def save_nvfp4(model: GPT2LMHeadModel, path: Path):
    checkpoint = quantize_gpt2(model)
    torch.save(checkpoint, path)


def load_quantized_gpt2(path: Path) -> GPT2LMHeadModel:
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True,
    )

    config = GPT2Config.from_dict(checkpoint["config"])
    model = GPT2LMHeadModel(config)

    state_dict = {}

    for name, data in checkpoint["quantized_weights"].items():
        q = NVFP4Tensor(
            packed_weights=data["packed_weights"],
            block_scales=data["block_scales"],
            global_scale=data["global_scale"],
            original_shape=data["original_shape"],
        )

        weight = dequantize_nvfp4(q)
        state_dict[name] = weight.T.contiguous()

    for name, weight in checkpoint["unquantized_weights"].items():
        if weight.is_floating_point():
            weight = weight.float()

        state_dict[name] = weight

    model.load_state_dict(state_dict, strict=True)
    model.tie_weights()

    return model.eval()


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument("--model-id", default="openai-community/gpt2", type=str)
    parser.add_argument("--save-path", type=str, required=True)

    args = parser.parse_args()

    model = GPT2LMHeadModel.from_pretrained(args.model_id)

    save_path = Path(args.save_path)
    save_nvfp4(model, save_path)

    print(f"Saved size: {save_path.stat().st_size / (1024**2):.2f} MB")
