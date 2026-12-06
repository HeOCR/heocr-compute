"""infer.py: read each image in a list with one vision-language model under vLLM; write out/raw/<id>.txt, out/timing.jsonl, out/meta.json.
The prompt text is fixed in this file and recorded by sha before any DEV page is read."""
import argparse, hashlib, json, time
from pathlib import Path

PROMPTS = {
    "generic": (
        "Transcribe this Hebrew document page exactly, in reading order (right to left; columns one after another). Do not translate, "
        "correct or summarise. Answer with one JSON object only: {\"blocks\": [...]}, where each block is "
        "{\"type\": \"heading\"|\"text\"|\"list_item\"|\"table\", \"lines\": [\"...\"]} for text, one string per printed line, or "
        "{\"type\": \"table\", \"rows\": [[\"cell\", ...], ...]} for a table, rows top to bottom and cells right to left as printed. "
        "Keep vowel points (niqqud) and punctuation as printed."),
    "dots_layout": (  # dots.ocr's own layout prompt (its repository, prompt_layout_all_en)
        "Please output the layout information from the PDF image, including each layout element's bbox, its category, and the "
        "corresponding text content within the bbox.\n\n1. Bbox format: [x1, y1, x2, y2]\n\n2. Layout Categories: The possible "
        "categories are ['Caption', 'Footnote', 'Formula', 'List-item', 'Page-footer', 'Page-header', 'Picture', 'Section-header', "
        "'Table', 'Text', 'Title'].\n\n3. Text Extraction & Formatting Rules:\n    - Picture: For the 'Picture' category, the text "
        "field should be omitted.\n    - Formula: Format its text as LaTeX.\n    - Table: Format its text as HTML.\n    - All Others "
        "(Text, Title, etc.): Format their text as Markdown.\n\n4. Constraints:\n    - The output text must be the original text from "
        "the image, with no translation.\n    - All layout elements must be sorted according to human reading order.\n\n5. Final "
        "Output: The entire output must be a single JSON object.\n"),
}

def prompt_sha(name): return hashlib.sha256(PROMPTS[name].encode()).hexdigest()

def main():
    a = argparse.ArgumentParser(); a.add_argument("--model"); a.add_argument("--rev", default="main"); a.add_argument("--prompt")
    a.add_argument("--list"); a.add_argument("--out"); a.add_argument("--max-tokens", type=int, default=6144)
    a.add_argument("--max-pixels", type=int, default=2048 * 2048); x = a.parse_args()
    from PIL import Image; import torch; from vllm import LLM, SamplingParams
    out = Path(x.out); (out / "raw").mkdir(parents=True, exist_ok=True)
    llm = LLM(model=x.model, revision=x.rev, trust_remote_code=True, max_model_len=16384, limit_mm_per_prompt={"image": 1},
              gpu_memory_utilization=0.9, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=x.max_tokens, seed=0)
    files = [l.strip() for l in open(x.list) if l.strip()]; base = Path(x.list).parent
    timing = open(out / "timing.jsonl", "w")
    for rel in files:
        im = Image.open(base / rel).convert("RGB"); w, h = im.size
        if w * h > x.max_pixels: s = (x.max_pixels / (w * h)) ** 0.5; im = im.resize((int(w * s), int(h * s)))
        msg = [{"role": "user", "content": [{"type": "image_pil", "image_pil": im}, {"type": "text", "text": PROMPTS[x.prompt]}]}]
        t = time.time(); r = llm.chat(msg, sp, use_tqdm=False)[0]; dt = time.time() - t
        (out / "raw" / (Path(rel).stem + ".txt")).write_text(r.outputs[0].text)
        timing.write(json.dumps(dict(id=Path(rel).stem, seconds=round(dt, 3), tokens=len(r.outputs[0].token_ids),
                                     finish=r.outputs[0].finish_reason, size=[w, h], fed=list(im.size))) + "\n"); timing.flush()
    (out / "meta.json").write_text(json.dumps(dict(model=x.model, rev=x.rev, prompt=x.prompt, prompt_sha256=prompt_sha(x.prompt),
        max_tokens=x.max_tokens, max_pixels=x.max_pixels, gpu=torch.cuda.get_device_name(0)), indent=1))

if __name__ == "__main__": main()
