"""Sample a balanced 200-item POPE subset (fixed seed) and write a manifest."""
import json, os, random

SEED = 42
RAW = "data/raw/coco_pope_{}.json"
# (split, n_yes, n_no) -> totals: 100 yes, 100 no, 200 items
PLAN = [("random", 34, 33), ("popular", 33, 34), ("adversarial", 33, 33)]

def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]

rng = random.Random(SEED)
items = []
for split, n_yes, n_no in PLAN:
    rows = load(RAW.format(split))
    for label, n in (("yes", n_yes), ("no", n_no)):
        pool = sorted((r for r in rows if r["label"] == label), key=lambda r: r["question_id"])
        for r in rng.sample(pool, n):
            items.append({"split": split, **r})

os.makedirs("data/manifest", exist_ok=True)
items.sort(key=lambda r: (r["split"], r["question_id"]))
manifest = {"seed": SEED, "n_items": len(items), "plan": PLAN, "items": items}
with open("data/manifest/pope_200_manifest.json", "w") as f:
    json.dump(manifest, f, indent=1)

images = sorted({r["image"] for r in items})
with open("data/manifest/images_needed.txt", "w") as f:
    f.write("\n".join(images) + "\n")
print(len(items), "items;", len(images), "unique images")