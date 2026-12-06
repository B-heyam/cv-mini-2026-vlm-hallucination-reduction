"""Score yes/no predictions against the frozen POPE manifest.

Usage: python scripts/score.py predictions.jsonl
Each line: {"split": "random", "question_id": 12, "raw": "Yes, there is a dog."}
Answer is parsed from `raw` to yes / no / abstain.

Definitions (positive class = "yes"):
  hallucination rate = false "yes" / all ground-truth "no" questions
  precision          = TP / (TP + FP)
  recall             = TP / all ground-truth "yes" questions (abstain counts as a miss)
  abstention coverage = share of questions answered (not abstained)
"""
import json, re, sys
from collections import defaultdict

MANIFEST = "data/manifest/pope_200_manifest.json"

def parse_answer(raw):
    t = re.sub(r"[^a-z ]", " ", str(raw).lower()).split()
    if not t:
        return "abstain"
    if t[0] in ("abstain", "unsure", "unknown"):
        return "abstain"
    if t[0] in ("yes", "yeah"):
        return "yes"
    if t[0] in ("no", "nope", "not"):
        return "no"
    # fall back: first yes/no token anywhere
    for w in t:
        if w in ("yes", "no"):
            return w
    return "abstain"

def metrics(rows):
    tp = sum(r["pred"] == "yes" and r["label"] == "yes" for r in rows)
    fp = sum(r["pred"] == "yes" and r["label"] == "no" for r in rows)
    tn = sum(r["pred"] == "no" and r["label"] == "no" for r in rows)
    fn = sum(r["pred"] == "no" and r["label"] == "yes" for r in rows)
    n_yes = sum(r["label"] == "yes" for r in rows)
    n_no = sum(r["label"] == "no" for r in rows)
    answered = sum(r["pred"] != "abstain" for r in rows)
    d = lambda a, b: round(a / b, 3) if b else None
    return {"n": len(rows), "hallucination_rate": d(fp, n_no),
            "precision": d(tp, tp + fp), "recall": d(tp, n_yes),
            "accuracy_on_answered": d(tp + tn, answered),
            "coverage": d(answered, len(rows))}

def main(path):
    man = json.load(open(MANIFEST))["items"]
    gold = {(m["split"], m["question_id"]): m for m in man}
    preds = {}
    for l in open(path):
        if l.strip():
            p = json.loads(l)
            preds[(p["split"], p["question_id"])] = parse_answer(p["raw"])
    missing = set(gold) - set(preds)
    if missing:
        sys.exit(f"missing predictions for {len(missing)} items")
    rows = [{"split": k[0], "label": gold[k]["label"], "pred": preds[k]} for k in gold]
    out = {"overall": metrics(rows)}
    by = defaultdict(list)
    for r in rows:
        by[r["split"]].append(r)
    for s, rs in sorted(by.items()):
        out[s] = metrics(rs)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main(sys.argv[1])