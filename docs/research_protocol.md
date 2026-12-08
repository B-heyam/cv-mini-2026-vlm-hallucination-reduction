# Research Protocol

## Study objective

Evaluate whether post-hoc visual verification reduces unsupported “yes” answers
from vision-language models (VLMs) on object-existence questions.

**Primary research question:** Can region-level or whole-image image evidence
reduce false “yes” answers without unacceptable loss of correct answers?

**Hypothesis:** Verification will reduce false “yes” answers, but stricter
thresholds will reduce recall and coverage. Region-level evidence is
expected to provide a useful comparison to whole-image similarity, although
no result in this small study should be treated as conclusive.

## Dataset

The study uses POPE object-existence questions built from COCO val2014 images.
The three source JSON files are:

- `data/raw/coco_pope_random.json`
- `data/raw/coco_pope_popular.json`
- `data/raw/coco_pope_adversarial.json`

The frozen manifest is
`data/manifest/pope_200_manifest.json`. It was sampled with seed 42 and
contains:

- 200 questions;
- 100 ground-truth “yes” questions;
- 100 ground-truth “no” questions;
- 34 random yes / 33 random no;
- 33 popular yes / 34 popular no;
- 33 adversarial yes / 33 adversarial no;
- 67 random, 67 popular, and 66 adversarial questions;
- 161 unique COCO images.

The manifest, rather than live sampling, determines the experiment items.
The image downloader fetches the images listed in
`data/manifest/images_needed.txt`.

## Models

### VLM baselines

| Name | Hugging Face model | Precision | Prompt |
|---|---|---|---|
| Qwen2-VL-2B | `Qwen/Qwen2-VL-2B-Instruct` | float16 | `<question> Answer with yes or no.` |
| SmolVLM-256M | `HuggingFaceTB/SmolVLM-256M-Instruct` | float32 | `<question> Answer with yes or no.` |

Run scripts:

- `scripts/run_baseline_vlm.py`
- `scripts/run_baseline_smolvlm.py`

Generation is greedy:

- `do_sample=False`;
- at most 10 new tokens;
- no sampling-based variance.

The reported run used the following Qwen and SmolVLM checkpoint revisions:

- Qwen2-VL-2B-Instruct: `1860c46`
- SmolVLM-256M-Instruct: `d039ab0`

The OWL-ViT checkpoint is `google/owlvit-base-patch32` (`cbc355f`) and the
CLIP checkpoint is `openai/clip-vit-base-patch32` (`3d74acf`).

## Image conditions

Each VLM and verifier is run on the same image condition:

1. **Clean:** original COCO val2014 image.
2. **Blur:** Pillow Gaussian blur with radius 4.
3. **Low resolution:** downsample each dimension by 8, then bicubicly
   upsample to the original dimensions.

Created by `scripts/degrade_images.py`:

- `data/degraded/blur/<image>.jpg`
- `data/degraded/lowres/<image>.jpg`

## Visual verifiers

For every question, extract the object name from the pattern
“Is there a/an … in the image?”.

The OWL-ViT query is `a photo of a <object>`. Its evidence score is the
maximum sigmoid detection confidence across predicted regions. The best
region box and normalized box area are also stored.

The CLIP query is the same text prompt. Its evidence score is cosine
similarity between the normalized whole-image and text embeddings.

Evidence scripts:

- `scripts/compute_evidence.py`
- `scripts/compute_clip_evidence.py`

The OWL-ViT threshold grid is:

`[0.05, 0.08, 0.10, 0.12, 0.15, 0.20, 0.25, 0.30]`

The CLIP threshold grid is:

`[0.16, 0.18, 0.20, 0.22, 0.24, 0.26]`

## Verification rule

Evidence is computed once per image/question/verifier and thresholds are
applied afterwards.

- If the VLM answer is “yes” and `evidence_score < threshold`, replace the
  answer with “abstain”.
- If the VLM answer is “no” or already abstains, do not change it.
- Answers beginning with `yes` or `yeah` are parsed as “yes”; answers
  beginning with `no`, `nope`, or `not` are parsed as “no”. Other or
  empty outputs are parsed as “abstain”.
- If a “yes” response is removed, a ground-truth “yes” is a correct answer
  lost and a ground-truth “no” is a false “yes” removed.

This rule is implemented by `scripts/apply_verifier.py` and
`scripts/make_results_table.py`.

## Metrics

The positive class is a ground-truth “yes” answer.

- **Hallucination rate:** false “yes” answers / all ground-truth “no”
  questions.
- **Precision:** true “yes” / (true “yes” + false “yes”).
- **Recall:** true “yes” / all ground-truth “yes” questions. An abstention
  counts as a missed correct answer.
- **Coverage:** questions that are answered “yes” or “no” / all questions.
- **Accuracy on answered:** correct answered questions / all
  yes-or-no answers.
- **Removed true positives:** correct “yes” answers changed to abstain.
- **Removed false positives:** false “yes” answers changed to abstain.

Overall and split-level values are reported. Confidence intervals for binary
rates use 95% Wilson intervals, where included. Threshold results are also
grouped by the random, popular, and adversarial POPE splits.

## Reproducibility procedure

Run from the repository root:

```bash
bash run_all.sh
```

The pipeline:

1. Build the fixed 200-item manifest.
2. Download the 161 required COCO images.
3. Create clean, blur, and low-resolution image conditions.
4. Run Qwen2-VL-2B and SmolVLM-256M for all conditions.
5. Generate OWL-ViT and CLIP evidence for all conditions.
6. Sweep verifier thresholds.
7. Write `results/results_table.csv`.
8. Generate aggregate and error-analysis figures.

No answer-generating model run uses sampling. Greedy VLM decoding and the
fixed evidence scores make threshold sweeps cheap and allow rerunning the
analysis without regenerating model predictions.

Dependencies should be pinned to the versions actually used before final
submission. The repository currently has unpinned dependency requirements.
The reported run used the environment described in the project paper:
PyTorch 2.14 and Transformers 5.24 in Google Colab.

Repository:
`https://github.com/B-heyam/cv-mini-2026-vlm-hallucination-reduction`

Protocol records commit `b2697478375a378e56309bccc656bfce4e616db0` and should
be checked against the commit containing the final manifest, predictions,
evidence, and results.

## Analysis plan

- Report plain VLM baselines for both models and all three image conditions.
- Compare OWL-ViT and CLIP at every threshold in the predefined grids.
- Identify the threshold that removes all false “yes” answers while removing
  the fewest correct “yes” answers.
- Calculate false “yes” counts before and after verification by POPE split.
- For the Qwen2-VL-2B low-resolution OWL-ViT analysis at threshold 0.10,
  classify outcomes and bucket ground-truth present objects by normalized
  box area:
  - small: below 1%;
  - medium: 1% to 10%;
  - large: above 10%.
- Generate concrete examples of caught false positives, missed false
  positives, removed true positives, and objects missed by the VLM.

## Limitations and interpretation

- The subset contains only 200 items, and each condition has only 2–6 false
  “yes” answers. Differences of one or two items are within substantial
  uncertainty.
- Thresholds are selected on the same items used for reported evaluation.
  This makes the selected-threshold results optimistic and does not provide
  an unbiased threshold estimate.
- Baseline hallucination rates are already low, leaving limited room for
  improvement.
- The study covers one dataset, two VLMs, one prompt, and one verifier
  checkpoint per approach.
- Blur and low resolution are controlled synthetic transformations, not a
  complete model of real-world image degradation.
- Correct-answer removal is not a recall gain: the verification method only
  changes “yes” answers to abstentions.
- Removing all false “yes” answers in this subset does not demonstrate that
  hallucination is eliminated.
- Region-level and whole-image evidence are compared at their respective
  grids, not by calibrating them to a shared evidence scale.

## Planned future validation

- Use a larger, held-out POPE test set.
- Select thresholds on a validation split and evaluate them once on a held-out
  test split.
- Test additional VLMs, prompts, object detectors, and degradation settings.
- Compare object detectors using stronger or tiled/region-specific evidence.
- Evaluate abstention policy costs when wrong “yes” answers and missing
  answers have different application-level costs.

## AI assistance

AI assistance was used to inspect and document the repository, verify the
experiment artifacts, draft this protocol, and summarize implementation
details. The experimental code and recorded results remain the source of
truth. AI-generated text and analysis should be reviewed by the project
authors before submission. The prompt log should be updated with the exact
prompts used for substantive AI-assisted coding or writing.