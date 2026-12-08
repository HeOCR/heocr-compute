"""Produce one status and transcription per operator-supplied page raster."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from data import ID, MODEL_PINS, digest, read_rows
from train import model_class, page_features


def transcribe(model, processor, image, max_tokens, max_pixels, backend="qwen"):
    tokenizer = processor.tokenizer
    eos = tokenizer.convert_tokens_to_ids(MODEL_PINS[backend][2])
    features = page_features(processor, image, max_pixels, backend).to(model.device)
    prefix = features["input_ids"].shape[1]
    result = model.generate(**features, do_sample=False, max_new_tokens=max_tokens, eos_token_id=eos)
    tokens = result[0, prefix:].tolist()
    terminated = bool(tokens) and tokens[-1] == eos
    complete = terminated and len(tokens) < max_tokens
    if terminated:
        tokens = tokens[:-1]
    answer = tokenizer.decode(tokens, skip_special_tokens=backend == "qwen", clean_up_tokenization_spaces=False)
    if not complete:
        return "truncated", answer
    if not answer.strip() or "<incomplete/>" in answer:
        return "incomplete", answer
    return "ok", answer


def run(args):
    import torch
    from PIL import Image
    from peft import PeftModel
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.base, local_files_only=True)
    model = model_class(args.backend).from_pretrained(
        args.base, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda:0")
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter, local_files_only=True)
    model.eval()
    seen = set()
    with args.output.open("x", encoding="utf-8") as stream, torch.inference_mode():
        for row in read_rows(args.pages):
            page_id, path = row["id"], Path(row["image"])
            if not ID.fullmatch(page_id) or page_id in seen or path != Path(path.name) or path.suffix != ".png":
                raise ValueError("invalid or duplicate inference page identity")
            seen.add(page_id)
            started = time.monotonic()
            path = args.pages.parent / path
            try:
                if path.is_symlink() or digest(path) != row["image_sha256"]:
                    raise ValueError("image identity mismatch")
                with Image.open(path) as image:
                    status, answer = transcribe(
                        model, processor, image.convert("RGB"), args.max_tokens, args.max_pixels, args.backend,
                    )
            except (RuntimeError, OSError, ValueError) as error:
                status, answer = f"error:{type(error).__name__}", ""
            stream.write(json.dumps({"id": page_id, "status": status, "text": answer,
                                     "seconds": time.monotonic() - started}, ensure_ascii=False) + "\n")
            stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "pages", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--backend", choices=MODEL_PINS, default="qwen")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--max-pixels", type=int, default=2352000)
    run(parser.parse_args())
