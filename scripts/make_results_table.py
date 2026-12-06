"""Collect every setting into one CSV: results/results_table.csv

Rows: (VLM, image condition, method, threshold).
Methods: plain (no verifier), clip (whole-image similarity), owl (region evidence).
Rule for both verifiers: VLM "yes" with evidence < threshold -> "abstain".
Columns also give hallucination rate per question type and how many true/false
"yes" answers the verifier removed.

Usage: python scripts/make_results_table.py
"""
import csv, json, os, sys
from score import parse_answer, metrics, MANIFEST

VLMS = {  # name -> {condition: predictions file}
    "qwen2-vl-2b": {"clean": "predictions/baseline_vlm.jsonl",
                    "blur": "predictions/qwen_blur.jsonl",
                    "lowres": "predictions/qwen_lowres.jsonl"},
    "smolvlm-256m": {"clean": "predictions/smolvlm_256m.jsonl",
                     "blur": "predictions/smol_blur.jsonl",
                     "lowres": "predictions/smol_lowres.jsonl"},
}
EVIDENCE = {  # method -> (folder, thresholds)
    "clip": ("evidence_clip", [0.16, 0.18, 0.20, 0.22, 0.24, 0.26]),
    "owl": ("evidence", [0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]),
}
SPLITS = ["random", "popular", "adversarial"]
OUT = "results/results_table.csv"

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

gold = {(m["split"], m["question_id"]): m for m in json.load(open(MANIFEST))["items"]}

def evaluate(pred, ev, thr):
    rows, rem_tp, rem_fp = [], 0, 0
    for k, g in gold.items():
        p = pred[k]
        if thr is not None and p == "yes" and ev[k] < thr:
            if g["label"] == "yes": rem_tp += 1
            else: rem_fp += 1
            p = "abstain"
        rows.append({"split": g["split"], "label": g["label"], "pred": p})
    m = metrics(rows)
    for s in SPLITS:
        m["halluc_" + s] = metrics([r for r in rows if r["split"] == s])["hallucination_rate"]
    m["removed_TP"], m["removed_FP"] = rem_tp, rem_fp
    return m

cols = ["vlm", "condition", "method", "threshold", "n", "hallucination_rate",
        "precision", "recall", "coverage", "accuracy_on_answered",
        "halluc_random", "halluc_popular", "halluc_adversarial",
        "removed_TP", "removed_FP"]
os.makedirs("results", exist_ok=True)
out_rows = []
for vlm, conds in VLMS.items():
    for cond, pred_path in conds.items():
        if not os.path.exists(pred_path):
            print("skip (missing):", pred_path); continue
        pred = {(p["split"], p["question_id"]): parse_answer(p["raw"]) for p in load(pred_path)}
        out_rows.append({"vlm": vlm, "condition": cond, "method": "plain", "threshold": "",
                         **evaluate(pred, None, None)})
        for method, (folder, thrs) in EVIDENCE.items():
            ev_path = f"{folder}/{cond}.jsonl"
            if not os.path.exists(ev_path):
                print("skip (missing):", ev_path); continue
            ev = {(e["split"], e["question_id"]): e["score"] for e in load(ev_path)}
            for t in thrs:
                out_rows.append({"vlm": vlm, "condition": cond, "method": method,
                                 "threshold": t, **evaluate(pred, ev, t)})
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in out_rows:
        w.writerow({c: r.get(c, "") for c in cols})
print(len(out_rows), "rows ->", OUT)
