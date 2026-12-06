"""Baseline: plain VLM answers each POPE question directly (no verification).

Usage: python scripts/run_baseline_vlm.py --out predictions/baseline_vlm.jsonl
"""
import argparse, json, os
import torch
from PIL import Image
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

MODEL = "Qwen/Qwen2-VL-2B-Instruct"
MANIFEST = "data/manifest/pope_200_manifest.json"
IMG_DIR = "data/raw/images"

ap = argparse.ArgumentParser()
ap.add_argument("--img_dir", default=IMG_DIR)
ap.add_argument("--out", default="predictions/baseline_vlm.jsonl")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

model = Qwen2VLForConditionalGeneration.from_pretrained(
    MODEL, torch_dtype=torch.float16, device_map="auto")
processor = AutoProcessor.from_pretrained(
    MODEL, min_pixels=256 * 28 * 28, max_pixels=640 * 28 * 28)

items = json.load(open(MANIFEST))["items"]
done = set()
if os.path.exists(args.out):
    for l in open(args.out):
        p = json.loads(l)
        done.add((p["split"], p["question_id"]))

with open(args.out, "a") as f:
    for i, it in enumerate(items, 1):
        key = (it["split"], it["question_id"])
        if key in done:
            continue
        img = Image.open(os.path.join(args.img_dir, it["image"])).convert("RGB")
        msgs = [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": it["text"] + " Answer with yes or no."}]}]
        text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        raw = processor.batch_decode(out[:, inputs.input_ids.shape[1]:],
                                     skip_special_tokens=True)[0].strip()
        f.write(json.dumps({"split": it["split"], "question_id": it["question_id"],
                            "raw": raw}) + "\n")
        f.flush()
        if i % 20 == 0:
            print(f"{i}/{len(items)}")
print("done")