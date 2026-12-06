"""Draw the trade-off figure from results/results_table.csv -> figures/tradeoff.png

For each (VLM, image condition) and each verifier, take the threshold that removes the
most false "yes" answers (ties: fewest correct answers removed) and plot
correct answers lost per false answer removed. Lower is better.

Usage: python scripts/make_figure.py
"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rows = list(csv.DictReader(open("results/results_table.csv")))
settings = []
for r in rows:
    s = (r["vlm"], r["condition"])
    if s not in settings:
        settings.append(s)

def best(vlm, cond, method):
    cand = [r for r in rows if (r["vlm"], r["condition"], r["method"]) == (vlm, cond, method)
            and int(r["removed_FP"]) > 0]
    if not cand:
        return None
    r = min(cand, key=lambda r: (-int(r["removed_FP"]), int(r["removed_TP"])))
    return int(r["removed_TP"]) / int(r["removed_FP"])

names = {"clip": "CLIP (whole image)", "owl": "OWL-ViT (regions)"}
labels = [f"{v}\n{c}" for v, c in settings]
x = list(range(len(settings)))
fig, ax = plt.subplots(figsize=(9, 4.5))
for i, m in enumerate(["clip", "owl"]):
    vals = [best(v, c, m) or 0 for v, c in settings]
    ax.bar([k + (i - 0.5) * 0.38 for k in x], vals, width=0.38, label=names[m])
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.set_ylabel("Correct answers lost per false answer removed")
ax.set_title("Cost of verification (lower is better)")
ax.legend()
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/tradeoff.png", dpi=200)
print("saved figures/tradeoff.png")
