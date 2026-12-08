# VLM Hallucination Reduction

This project evaluates whether visual verification can reduce object hallucinations
from vision-language models (VLMs). It compares:

- **OWL-ViT region evidence** as the proposed verifier;
- **CLIP whole-image similarity** as a baseline verifier;
- **Qwen2-VL-2B** and **SmolVLM-256M** as answering VLMs;
- Clean, blurred, and low-resolution images.

The experiment uses a frozen 200-item subset of POPE questions about COCO
val2014 images. When a VLM answers “yes” but the verifier evidence is below a
threshold, the answer is changed to “abstain”.

## Research question

Can post-hoc visual verification reduce unsupported “yes” answers while
preserving answer coverage?

## Repository layout

```text
Configs/                   Experiment configuration
data/manifest/             Frozen POPE manifest and required image names
data/raw/                  POPE source JSON files
documentation/             Data-source documentation
docs/                      Research protocol and literature matrix
evidence/                  OWL-ViT evidence
evidence_clip/             CLIP evidence
predictions/               Raw VLM predictions
results/                   Metrics and error-analysis tables
figures/                   Generated result figures
scripts/                   Sampling, generation, verification, and analysis
```

## Dataset

The fixed manifest contains 200 POPE questions and 161 unique COCO images:

- 100 ground-truth “yes” questions;
- 100 ground-truth “no” questions;
- 67 random, 67 popular, and 66 adversarial questions;
- Seed 42 used for deterministic sampling.

The manifest is stored at
`data/manifest/pope_200_manifest.json`.

## Models and conditions

| Role | Model |
|---|---|
| VLM | Qwen2-VL-2B-Instruct |
| VLM | SmolVLM-256M-Instruct |
| Region verifier | OWL-ViT base-patch32 |
| Whole-image verifier | CLIP ViT-B/32 |

Image conditions:

- Clean COCO image;
- Gaussian blur with radius 4;
- Downsample by 1/8 and bicubicly restore to the original dimensions.

## Setup

Python 3 and a CUDA-enabled GPU are recommended. Run the commands from the
project root.

```bash
python -m pip install -r requirements.txt
```

The required package versions should be pinned before final reproduction.
The dependencies currently include PyTorch, Transformers, Accelerate, Pillow,
and Matplotlib.

The three source POPE JSON files must be placed in `data/raw/`:

```text
coco_pope_random.json
coco_pope_popular.json
coco_pope_adversarial.json
```

These files come from the POPE repository at
<https://github.com/AoiDragon/POPE>, specifically the COCO output files under
`output/coco/`. They are external inputs and are not downloaded automatically
by `run_all.sh`.

## Reproduce the experiment

On Linux or Google Colab:

```bash
bash run_all.sh
```

The pipeline:

1. Samples the fixed manifest and lists required COCO images.
2. Downloads the images.
3. Creates the blur and low-resolution versions.
4. Runs both VLM baselines.
5. Generates OWL-ViT and CLIP evidence.
6. Applies the threshold sweeps.
7. Writes the results table and figures.

Individual stages can also be run separately. For example:

```bash
python scripts/make_manifest.py
python scripts/download_images.py
python scripts/degrade_images.py

python scripts/run_baseline_vlm.py \
  --img_dir data/raw/images \
  --out predictions/baseline_vlm.jsonl

python scripts/run_baseline_smolvlm.py \
  --img_dir data/raw/images \
  --out predictions/smolvlm_256m.jsonl

python scripts/compute_evidence.py \
  --img_dir data/raw/images \
  --out evidence/clean.jsonl

python scripts/compute_clip_evidence.py \
  --img_dir data/raw/images \
  --out evidence_clip/clean.jsonl

python scripts/make_results_table.py
```

## Scoring

The positive class is “yes”. A “yes” prediction is false-positive if the
ground-truth label is “no”.

Reported metrics include:

- Hallucination rate;
- Precision;
- Recall;
- Coverage;
- Accuracy on answered questions;
- True-positive and false-positive answers removed by verification.

Score an individual prediction file with:

```bash
python scripts/score.py predictions/baseline_vlm.jsonl
```

Apply an OWL-ViT or CLIP threshold sweep with:

```bash
python scripts/apply_verifier.py \
  --pred predictions/qwen_lowres.jsonl \
  --evidence evidence/lowres.jsonl \
  --thr 0.05 0.08 0.10 0.12 0.15 0.20 0.25 0.30
```

## Outputs

- [results/results_table.csv](results/results_table.csv) contains baseline,
  OWL-ViT, and CLIP results for every model, condition, and threshold.
- [figures/tradeoff.png](figures/tradeoff.png) compares verification cost.
- [figures/errors_qwen_lowres.png](figures/errors_qwen_lowres.png) summarizes
  the low-resolution Qwen/OWL-ViT error analysis.
- [docs/research_protocol.md](docs/research_protocol.md) documents the
  experiment protocol and limitations.

## Expected result

Verification can remove false “yes” answers, but stricter thresholds also
remove correct “yes” answers and reduce recall and coverage. Neither verifier
consistently outperforms the other across all settings in this small study.

The reported thresholds were selected on the same 200 items used for
evaluation, so the verifier results should be interpreted as indicative rather
than as an unbiased held-out estimate.
