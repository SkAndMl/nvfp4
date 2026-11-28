import math

import torch
from torch.nn import functional as F
from transformers import GPT2LMHeadModel

from nvfp4.checkpoint import load_quantized_gpt2


@torch.inference_mode()
def compare_logits(
    original_model: GPT2LMHeadModel,
    quantized_model: GPT2LMHeadModel,
    inputs,
) -> dict:
    original_logits: torch.Tensor = original_model(**inputs).logits
    quantized_logits: torch.Tensor = quantized_model(**inputs).logits

    mse = (original_logits - quantized_logits).square().mean()

    cosine_sim = F.cosine_similarity(
        original_logits,
        quantized_logits,
        dim=-1,
    ).mean()

    top1_agreement = (
        (original_logits.argmax(dim=-1) == quantized_logits.argmax(dim=-1))
        .float()
        .mean()
    )

    kl_div = (
        F.kl_div(
            quantized_logits.log_softmax(dim=-1),
            original_logits.softmax(dim=-1),
            reduction="none",
        )
        .sum(dim=-1)
        .mean()
    )

    return {
        "mse": mse.item(),
        "cosine_similarity": cosine_sim.item(),
        "top1_agreement": top1_agreement.item(),
        "kl_divergence": kl_div.item(),
    }


@torch.inference_mode()
def evaluate_perplexity(
    model: GPT2LMHeadModel,
    input_ids: torch.Tensor,
    stride: int = 512,
) -> float:

    total_nll = 0
    total_tokens = 0

    device = next(model.parameters()).device
    context_length = model.config.n_positions

    assert 0 < stride < context_length

    seq_len = input_ids.shape[-1]

    for begin in range(0, seq_len, stride):
        end = min(seq_len, begin + stride)
        start = max(0, end - context_length)

        window = input_ids[:, start:end]

        logits: torch.Tensor = model(window).logits

        prediction_logits = logits[:, begin - start : -1, :]
        targets = input_ids[:, begin + 1 : end].to(device)

        loss = F.cross_entropy(
            prediction_logits.reshape(-1, prediction_logits.size(-1)),
            targets.reshape(-1),
            reduction="sum",
        )

        total_nll += loss.item()
        total_tokens += targets.numel()

    return math.exp(total_nll / total_tokens)


if __name__ == "__main__":
    from argparse import ArgumentParser
    from pathlib import Path

    from datasets import load_dataset
    from transformers import AutoTokenizer

    parser = ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)

    args = parser.parse_args()

    quantized_model = load_quantized_gpt2(Path(args.model_path))
    original_model = GPT2LMHeadModel.from_pretrained(quantized_model.name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(quantized_model.name_or_path)

    inputs = tokenizer(
        "The development of modern computing has fundamentally "
        "changed the way humans interact with information.",
        return_tensors="pt",
    )

    print(compare_logits(original_model, quantized_model, inputs))

    dataset = load_dataset(
        "Salesforce/wikitext",
        "wikitext-2-raw-v1",
        split="test",
    )

    text = "\n\n".join(dataset["text"])

    input_ids = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=False,
    )["input_ids"]

    input_ids = input_ids[:, :16384]

    original_ppl = evaluate_perplexity(original_model, input_ids)
    quantized_ppl = evaluate_perplexity(quantized_model, input_ids)

    degradation = ((quantized_ppl / original_ppl) - 1) * 100

    print(f"Original perplexity:  {original_ppl:.4f}")
    print(f"Quantized perplexity: {quantized_ppl:.4f}")
    print(f"PPL increase:         {degradation:.2f}%")
