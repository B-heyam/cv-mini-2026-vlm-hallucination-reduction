"""Compute image-region evidence for each POPE question with OWL-ViT.

For each question, the object is queried as "a photo of a <object>". Evidence score =
max detection confidence over image regions. We also save the box of the best region
(normalised cx, cy, w, h) and its area fraction (for small-object analysis).

Usage: python scripts/compute_evidence.py --img_dir data/raw/images --out evidence/clean.jsonl
"""
import argparse, json, os, re
import torch
from PIL import Image
from transformers import OwlViTProcessor, OwlViTForObjectDetection

MODEL = "google/owlvit-base-patch32"
MANIFEST = "data/manifest/pope_200_manifest.json"

def object_of(question):
    m = re.match(r"Is there an? (.+) in the image\?", question.strip())
    return m.group(1) if m else None

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_dir", default="data/raw/images")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = OwlViTProcessor.from_pretrained(MODEL)
    model = OwlViTForObjectDetection.from_pretrained(MODEL).to(device).eval()

    items = json.load(open(MANIFEST))["items"]
    with open(args.out, "w") as f:
        for i, it in enumerate(items, 1):
            obj = object_of(it["text"])
            if obj is None:
                raise ValueError("cannot parse object from: " + it["text"])
            img = Image.open(os.path.join(args.img_dir, it["image"])).convert("RGB")
            inputs = processor(text=[[f"a photo of a {obj}"]], images=img,
                               return_tensors="pt").to(device)
            with torch.no_grad():
                out = model(**inputs)
            scores = out.logits[0, :, 0].sigmoid()
            k = int(scores.argmax())
            cx, cy, w, h = [float(v) for v in out.pred_boxes[0, k]]
            f.write(json.dumps({"split": it["split"], "question_id": it["question_id"],
                                "object": obj, "score": float(scores[k]),
                                "box": [cx, cy, w, h], "box_area": w * h}) + "\n")
            if i % 50 == 0:
                print(f"{i}/{len(items)}")
    print("done")
