"""Baseline 2: SmolVLM-256M answers each POPE question directly (no verification).

Usage: python scripts/run_baseline_smolvlm.py --out predictions/smolvlm_256m.jsonl
"""
import argparse, json, os
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForImageTextToText

MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
MANIFEST = "data/manifest/pope_200_manifest.json"
IMG_DIR = "data/raw/images"

ap = argparse.ArgumentParser()
ap.add_argument("--img_dir", default=IMG_DIR)
ap.add_argument("--out", default="predictions/smolvlm_256m.jsonl")
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = AutoProcessor.from_pretrained(MODEL)
model = AutoModelForImageTextToText.from_pretrained(
    MODEL, torch_dtype=torch.float32).to(device).eval()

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
        prompt = processor.apply_chat_template(msgs, add_generation_prompt=True)
        inputs = processor(text=prompt, images=[img], return_tensors="pt").to(device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=10, do_sample=False)
        raw = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                     skip_special_tokens=True)[0].strip()
        f.write(json.dumps({"split": it["split"], "question_id": it["question_id"],
                            "raw": raw}) + "\n")
        f.flush()
        if i % 20 == 0:
            print(f"{i}/{len(items)}")
print("done")