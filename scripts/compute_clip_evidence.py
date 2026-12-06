"""Baseline verifier evidence: whole-image CLIP similarity (no regions).

For each question, score = cosine similarity between the whole image and the text
"a photo of a <object>". Output has the same format as compute_evidence.py, so
scripts/apply_verifier.py works on it unchanged (use thresholds in the CLIP range,
roughly 0.15-0.30).

Usage: python scripts/compute_clip_evidence.py --img_dir data/raw/images --out evidence_clip/clean.jsonl
"""
import argparse, json, os
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from compute_evidence import object_of

MODEL = "openai/clip-vit-base-patch32"
MANIFEST = "data/manifest/pope_200_manifest.json"

ap = argparse.ArgumentParser()
ap.add_argument("--img_dir", default="data/raw/images")
ap.add_argument("--out", required=True)
args = ap.parse_args()
os.makedirs(os.path.dirname(args.out), exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
processor = CLIPProcessor.from_pretrained(MODEL)
model = CLIPModel.from_pretrained(MODEL).to(device).eval()

items = json.load(open(MANIFEST))["items"]
with open(args.out, "w") as f:
    for i, it in enumerate(items, 1):
        obj = object_of(it["text"])
        if obj is None:
            raise ValueError("cannot parse object from: " + it["text"])
        img = Image.open(os.path.join(args.img_dir, it["image"])).convert("RGB")
        inputs = processor(text=[f"a photo of a {obj}"], images=img,
                           return_tensors="pt", padding=True).to(device)
        with torch.no_grad():
            out = model(**inputs)
        score = float((out.image_embeds * out.text_embeds).sum())  # both L2-normalised
        f.write(json.dumps({"split": it["split"], "question_id": it["question_id"],
                            "object": obj, "score": score}) + "\n")
        if i % 50 == 0:
            print(f"{i}/{len(items)}")
print("done")
