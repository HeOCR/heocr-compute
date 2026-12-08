"""Run a Qwen3-VL assistant-only LoRA training smoke or bounded training run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import time

from data import MODEL_PINS, PROMPT, digest, read_rows


def load_dataset(root, base, backend="qwen"):
    dataset = json.loads((root / "dataset.json").read_text(encoding="utf-8"))
    metadata = (dataset["schema"], dataset["model"], dataset["revision"])
    model, revision, _ = MODEL_PINS[backend]
    if metadata != ("heocr.vlm.train.v1", model, revision):
        raise ValueError("unsupported dataset or model pin")
    if (digest(base / "tokenizer.json") != dataset["tokenizer_sha256"]
            or digest(root / "train.jsonl") != dataset["train_sha256"]):
        raise ValueError("TRAIN roster or tokenizer hash mismatch")
    rows = list(read_rows(root / "train.jsonl"))
    if not rows:
        raise ValueError("empty TRAIN roster")
    return rows


def model_class(backend):
    if backend == "granite":
        from transformers import GraniteDoclingForConditionalGeneration
        return GraniteDoclingForConditionalGeneration
    from transformers import Qwen3VLForConditionalGeneration
    return Qwen3VLForConditionalGeneration


def page_features(processor, image, max_pixels, backend="qwen"):
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if backend == "granite":
        tile = processor.image_processor.size
        total_tiles = max_pixels // (tile["height"] * tile["width"])
        if total_tiles < 1:
            raise ValueError("image pixel budget cannot fit one Granite tile")
        # A multi-tile page also carries a full-page thumbnail.
        images_kwargs = {"max_patches": max(1, total_tiles - 1), "dense_max_patches": 0}
    else:
        images_kwargs = {"size": {"longest_edge": max_pixels, "shortest_edge": 56 * 56}}
    return processor(text=[prompt], images=[image], return_tensors="pt", images_kwargs=images_kwargs)


def make_batch(processor, image, target, device, context, max_pixels, backend="qwen"):
    import torch

    features = page_features(processor, image, max_pixels, backend)
    prefix = features["input_ids"]
    if prefix.shape[1] + len(target) > context:
        raise ValueError("full page and target exceed training context; truncation is disabled")
    output = torch.tensor([target], dtype=prefix.dtype)
    features["input_ids"] = torch.cat((prefix, output), dim=1)
    features["attention_mask"] = torch.ones_like(features["input_ids"])
    # When Transformers returns multimodal token types, appended targets are text.
    if "mm_token_type_ids" in features:
        features["mm_token_type_ids"] = torch.cat((features["mm_token_type_ids"], torch.zeros_like(output)), dim=1)
    features["labels"] = torch.cat((torch.full_like(prefix, -100), output), dim=1)
    return features.to(device)


def run(args):
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("a BF16 CUDA GPU is required")
    torch.manual_seed(args.seed)
    device = torch.device("cuda:0")
    rows = load_dataset(args.dataset, args.base, args.backend)
    if args.synthetic_only and any(row["origin"] not in {"hdocsyngen-invented", "synthgen"} for row in rows):
        raise ValueError("smoke training only accepts invented synthetic pages")
    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    model = model_class(args.backend).from_pretrained(
        args.base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False
    # Target language attention modules only and leave the vision tower frozen.
    language_layers = ".text_model.layers." if args.backend == "granite" else ".language_model.layers."
    targets = [name for name, _ in model.named_modules()
               if language_layers in name and name.endswith((".q_proj", ".v_proj"))]
    if not targets:
        raise ValueError("model has no expected language attention modules")
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=targets, task_type="CAUSAL_LM"))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    print(json.dumps({"status": "training", "gpu": torch.cuda.get_device_name(device), "pages": len(rows)}), flush=True)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    torch.cuda.reset_peak_memory_stats(device)
    optimizer.zero_grad(set_to_none=True)
    measured_pages = measured_tokens = 0
    measured_seconds = 0.0
    for step in range(args.steps):
        if step and step % len(rows) == 0:
            rng.shuffle(rows)
        row = rows[step % len(rows)]
        start = time.monotonic()
        path = args.dataset / row["image"]
        if digest(path) != row["image_sha256"]:
            raise ValueError("TRAIN image hash mismatch")
        with Image.open(path) as image:
            batch = make_batch(processor, image.convert("RGB"), row["target_ids"], device,
                               args.context, args.max_pixels, args.backend)
        result = model(**batch, use_cache=False)
        loss = result.loss
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite training loss")
        (loss / args.accumulate).backward()
        if (step + 1) % args.accumulate == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(device)
        elapsed = time.monotonic() - start
        if step >= args.warmup:
            measured_pages += 1
            measured_tokens += len(row["target_ids"])
            measured_seconds += elapsed
        print(json.dumps({"page_step": step + 1, "seconds": elapsed, "target_tokens": len(row["target_ids"]),
                          "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1 << 20)}), flush=True)
    metrics = {"measured_pages": measured_pages, "timed_seconds": measured_seconds,
               "pages_per_second": measured_pages / measured_seconds,
               "target_tokens_per_second": measured_tokens / measured_seconds,
               "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / (1 << 20),
               "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / (1 << 20),
               "device_total_mib": torch.cuda.get_device_properties(device).total_memory / (1 << 20)}
    if args.save_adapter:
        model.save_pretrained(args.output / "adapter", safe_serialization=True)
    (args.output / "training.json").write_text(json.dumps(metrics, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(metrics, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "dataset", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--backend", choices=MODEL_PINS, default="qwen")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=1)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--max-pixels", type=int, default=2352000)
    parser.add_argument("--seed", type=int, default=73000)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save-adapter", action="store_true")
    parser.add_argument("--synthetic-only", action="store_true")
    args = parser.parse_args()
    if not (0 <= args.warmup < args.steps and args.accumulate >= 1 and args.steps % args.accumulate == 0):
        parser.error("provide timed steps and complete accumulation windows")
    run(args)


if __name__ == "__main__":
    main()
