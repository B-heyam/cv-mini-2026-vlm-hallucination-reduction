"""Apply the region-evidence verifier to VLM predictions and sweep thresholds.

Rule: if the VLM says "yes" but evidence score < threshold -> answer becomes "abstain".
Usage:
  python scripts/apply_verifier.py --pred predictions/qwen_blur.jsonl \
      --evidence evidence/blur.jsonl --thr 0.05 0.1 0.15 0.2 0.3 [--save 0.1 --out verified.jsonl]
"""
import argparse, json, sys
from score import parse_answer, metrics, MANIFEST

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True)
ap.add_argument("--evidence", required=True)
ap.add_argument("--thr", type=float, nargs="+", required=True)
ap.add_argument("--save", type=float, help="threshold whose verified predictions to save")
ap.add_argument("--out")
args = ap.parse_args()

gold = {(m["split"], m["question_id"]): m["label"] for m in json.load(open(MANIFEST))["items"]}
pred = {(p["split"], p["question_id"]): parse_answer(p["raw"]) for p in load(args.pred)}
ev = {(e["split"], e["question_id"]): e["score"] for e in load(args.evidence)}

def run(thr):
    rows = []
    for k, label in gold.items():
        p = pred[k]
        if p == "yes" and ev[k] < thr:
            p = "abstain"
        rows.append({"label": label, "pred": p, "key": k})
    return rows

base = metrics([{"label": gold[k], "pred": pred[k]} for k in gold])
print(f"{'thr':>6} {'halluc':>7} {'prec':>6} {'recall':>7} {'cover':>6} {'removed_TP':>10} {'removed_FP':>10}")
print(f"{'none':>6} {base['hallucination_rate']:>7} {base['precision']:>6} {base['recall']:>7} {base['coverage']:>6} {0:>10} {0:>10}")
for thr in args.thr:
    rows = run(thr)
    m = metrics(rows)
    rem_tp = sum(1 for r in rows if pred[r["key"]] == "yes" and r["pred"] == "abstain" and r["label"] == "yes")
    rem_fp = sum(1 for r in rows if pred[r["key"]] == "yes" and r["pred"] == "abstain" and r["label"] == "no")
    print(f"{thr:>6} {m['hallucination_rate']:>7} {m['precision']:>6} {m['recall']:>7} {m['coverage']:>6} {rem_tp:>10} {rem_fp:>10}")
    if args.save is not None and abs(args.save - thr) < 1e-9 and args.out:
        with open(args.out, "w") as f:
            for r in rows:
                f.write(json.dumps({"split": r["key"][0], "question_id": r["key"][1], "raw": r["pred"]}) + "\n")
