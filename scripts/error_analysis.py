"""Error analysis for one setting (VLM predictions + OWL-ViT evidence + threshold).

Prints: error counts, hallucination rate by question type, and a small-object breakdown.
Writes results/errors_<tag>.csv with every interesting case (to pick paper examples from).

Case types:
  false_yes      VLM said yes, object absent, verifier did NOT catch it
  fixed_yes      VLM said yes, object absent, verifier turned it into abstain
  missed_object  VLM said no, object present (missing-object error)
  lost_correct   VLM said yes correctly, verifier wrongly turned it into abstain

Object size = area fraction of the best-scoring OWL-ViT box (a proxy for object size,
not ground truth).

Usage: python scripts/error_analysis.py --pred predictions/qwen_blur.jsonl \
           --evidence evidence/blur.jsonl --thr 0.1 --tag qwen_blur
"""
import argparse, csv, json, os
from collections import defaultdict
from score import parse_answer, MANIFEST

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--evidence", required=True, help="OWL-ViT evidence file (needs box_area)")
ap.add_argument("--thr", type=float, required=True)
ap.add_argument("--tag", required=True)
args = ap.parse_args()

load = lambda p: [json.loads(l) for l in open(p) if l.strip()]
gold = {(m["split"], m["question_id"]): m for m in json.load(open(MANIFEST))["items"]}
pred = {(p["split"], p["question_id"]): parse_answer(p["raw"]) for p in load(args.pred)}
ev = {(e["split"], e["question_id"]): e for e in load(args.evidence)}

BUCKETS = [("small (<1% of image)", 0.01), ("medium (1-10%)", 0.10), ("large (>10%)", 9)]
bucket_of = lambda a: next(n for n, hi in BUCKETS if a < hi)

cases, count = [], defaultdict(int)
by_split = defaultdict(lambda: [0, 0, 0])      # n_no, false_yes_before, false_yes_after
size = defaultdict(lambda: [0, 0, 0])          # n_present, vlm_correct_yes, kept_after_verifier
for k, g in gold.items():
    p, e, label = pred[k], ev[k], g["label"]
    removed = p == "yes" and e["score"] < args.thr
    ctype = None
    if label == "no":
        by_split[g["split"]][0] += 1
        if p == "yes":
            by_split[g["split"]][1] += 1
            if removed: ctype = "fixed_yes"
            else:
                ctype = "false_yes"; by_split[g["split"]][2] += 1
    else:
        b = bucket_of(e["box_area"])
        size[b][0] += 1
        if p == "yes":
            size[b][1] += 1
            if removed: ctype = "lost_correct"
            else: size[b][2] += 1
        elif p == "no":
            ctype = "missed_object"
    if ctype:
        count[ctype] += 1
        cases.append({"type": ctype, "split": g["split"], "question_id": g["question_id"],
                      "image": g["image"], "object": e["object"], "vlm_answer": p,
                      "evidence_score": round(e["score"], 4),
                      "box_area": round(e["box_area"], 4)})

print(f"== {args.tag}  (threshold {args.thr})")
for t in ["false_yes", "fixed_yes", "missed_object", "lost_correct"]:
    print(f"{t:14s} {count[t]}")
print("\nHallucination rate by question type (before -> after verifier):")
for s in ["random", "popular", "adversarial"]:
    n, b, a = by_split[s]
    print(f"  {s:12s} {b}/{n} -> {a}/{n}")
print("\nTrue objects by size (n present | VLM said yes | kept after verifier):")
for name, _ in BUCKETS:
    n, y, kept = size[name]
    print(f"  {name:22s} {n:3d} | {y:3d} | {kept:3d}")

os.makedirs("results", exist_ok=True)
path = f"results/errors_{args.tag}.csv"
with open(path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(cases[0].keys()) if cases else ["type"])
    w.writeheader(); w.writerows(sorted(cases, key=lambda c: c["type"]))
print("\nsaved", path)

# ---- figure -> figures/errors_<tag>.png
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))

# 1) what happened to each kind of answer
ax = axes[0]
names = ["False 'yes'\ncaught", "False 'yes'\nmissed", "Correct 'yes'\nwrongly removed", "Object missed\nby VLM"]
vals = [count["fixed_yes"], count["false_yes"], count["lost_correct"], count["missed_object"]]
bars = ax.bar(names, vals, color=["#2a9d8f", "#e76f51", "#e9c46a", "#8d99ae"])
ax.bar_label(bars)
ax.set_title("Answer outcomes")
ax.tick_params(axis="x", labelsize=8)

# 2) hallucination by question type, before vs after
ax = axes[1]
splits = ["random", "popular", "adversarial"]
before = [by_split[s][1] for s in splits]
after = [by_split[s][2] for s in splits]
xs = range(len(splits))
b1 = ax.bar([x - 0.2 for x in xs], before, 0.4, label="Before verifier", color="#e76f51")
b2 = ax.bar([x + 0.2 for x in xs], after, 0.4, label="After verifier", color="#2a9d8f")
ax.bar_label(b1); ax.bar_label(b2)
ax.set_xticks(list(xs)); ax.set_xticklabels(splits)
ax.set_ylabel("False 'yes' answers")
ax.yaxis.set_major_locator(MaxNLocator(integer=True))
ax.set_title("By question type")
ax.legend(fontsize=8)

# 3) true objects by size: VLM said yes vs kept after verifier
ax = axes[2]
bn = [n.split(" (")[0] for n, _ in BUCKETS]
yes = [size[n][1] for n, _ in BUCKETS]
kept = [size[n][2] for n, _ in BUCKETS]
b1 = ax.bar([x - 0.2 for x in range(3)], yes, 0.4, label="VLM said yes", color="#8d99ae")
b2 = ax.bar([x + 0.2 for x in range(3)], kept, 0.4, label="Kept after verifier", color="#264653")
ax.bar_label(b1); ax.bar_label(b2)
ax.set_xticks(range(3)); ax.set_xticklabels(bn)
ax.set_xlabel("Object size (share of image)")
ax.set_ylabel("Correct 'yes' answers")
ax.set_title("Small objects")
ax.legend(fontsize=8)

fig.suptitle(f"Error analysis: {args.tag} (threshold {args.thr})")
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
figpath = f"figures/errors_{args.tag}.png"
fig.savefig(figpath, dpi=200)
print("saved", figpath)
