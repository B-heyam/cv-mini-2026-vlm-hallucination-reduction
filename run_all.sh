#!/usr/bin/env bash
# Reproduce all results. Needs a GPU (tested layout: Colab T4). Run from the project root.
# Prerequisite: data/raw/coco_pope_{random,popular,adversarial}.json (from github.com/AoiDragon/POPE, output/coco/)
set -euo pipefail

pip install -q -r requirements.txt

# 1. frozen 200-item subset + its images
python scripts/make_manifest.py
python scripts/download_images.py
python scripts/degrade_images.py

# 2. VLM baselines: 2 models x 3 image conditions
python scripts/run_baseline_vlm.py     --img_dir data/raw/images       --out predictions/baseline_vlm.jsonl
python scripts/run_baseline_vlm.py     --img_dir data/degraded/blur    --out predictions/qwen_blur.jsonl
python scripts/run_baseline_vlm.py     --img_dir data/degraded/lowres  --out predictions/qwen_lowres.jsonl
python scripts/run_baseline_smolvlm.py --img_dir data/raw/images       --out predictions/smolvlm_256m.jsonl
python scripts/run_baseline_smolvlm.py --img_dir data/degraded/blur    --out predictions/smol_blur.jsonl
python scripts/run_baseline_smolvlm.py --img_dir data/degraded/lowres  --out predictions/smol_lowres.jsonl

# 3. verifier evidence: region (OWL-ViT, proposed) and whole-image (CLIP, baseline)
python scripts/compute_evidence.py      --img_dir data/raw/images      --out evidence/clean.jsonl
python scripts/compute_evidence.py      --img_dir data/degraded/blur   --out evidence/blur.jsonl
python scripts/compute_evidence.py      --img_dir data/degraded/lowres --out evidence/lowres.jsonl
python scripts/compute_clip_evidence.py --img_dir data/raw/images      --out evidence_clip/clean.jsonl
python scripts/compute_clip_evidence.py --img_dir data/degraded/blur   --out evidence_clip/blur.jsonl
python scripts/compute_clip_evidence.py --img_dir data/degraded/lowres --out evidence_clip/lowres.jsonl

# 4. results table, figures, error analysis
python scripts/make_results_table.py
python scripts/make_figure.py
python scripts/error_analysis.py --pred predictions/qwen_lowres.jsonl --evidence evidence/lowres.jsonl --thr 0.1 --tag qwen_lowres
echo "done: see results/ and figures/"
