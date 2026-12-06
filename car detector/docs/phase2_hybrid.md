# Phase 2: combining YOLO and the ViT

Question: does combining a detector and a transformer classifier improve fine-grained recognition, and at what cost in latency?

Everything in this phase uses the **existing checkpoints**. No model is retrained.
* Thresholds, weights and temperatures are chosen on the **validation split only**.
* The test set is used once per system, for the final numbers.
* Every system is reported on the full and the clean test set (Phase 1), with paired tests against YOLO.

## Run

```bash
python scripts/run_roi_classification.py   # GPU, ~15 min: the ViT on cropped / masked images (val + test)
python scripts/evaluate_hybrids.py         # CPU, ~1 min: systems A-E, tables, figures -> results/phase2/
```

## Architectures

```mermaid
flowchart LR
    I[image] --> Y[YOLO11s] --> A[A: class of the top box]
    I --> V[ViT-B/16 384] --> B[B: class of the image]
    Y -- top box --> R[ROI: crop / letterbox / mask] --> V2[ViT-B/16 384] --> C[C: class of the ROI]
    Y -- p_Y --> F((fusion))
    V -- p_V --> F --> D[D: fused class]
    Y -- p_Y --> G{YOLO unsure?}
    G -- no --> E1[E: YOLO answer]
    G -- yes --> V3[ViT] --> F2((fusion)) --> E2[E: fused answer]
```

Notation:
* C = 195 classes.
* YOLO: s ∈ (0,1)^C, the class scores of the top box, taken before NMS (Phase 1).
* ViT: z ∈ ℝ^C, the logits.
* Calibrated probabilities, with temperatures fitted on val in Phase 1:

  p_Y = softmax(logit(s) / T_Y),  p_V = softmax(z / T_V)

### A, B: baselines
These are the Phase 1 models, unchanged.

### C: sequential hybrid (detect, then classify the region)

YOLO's top box b = (x₁, y₁, x₂, y₂), with w = x₂ − x₁ and h = y₂ − y₁, defines a region of interest (ROI). Variants:

| variant | ROI given to the ViT |
|---|---|
| tight | the box, resized to 384 × 384 without keeping the aspect ratio (as in ViT training) |
| margin 10 % / 20 % | box enlarged by m·w left and right and m·h top and bottom, clipped to the image, then resized |
| letterbox | margin-10 % crop resized so that its long side is 384, then padded with grey (aspect ratio kept) |
| background masked | the **whole image**, with the pixels outside the margin-10 % box replaced by grey, then resized as in training |

* Each variant is run twice: once with YOLO's box and once with the **ground-truth box (oracle)**.
  * The oracle shows how much is lost to localisation errors.
  * The difference oracle − YOLO-box is the cost of using YOLO as the localiser.
* Grey = (128, 128, 128). After the ViT's normalisation (mean 0.5, std 0.5), this is exactly 0, the "no signal" input.
* If YOLO finds no box (2 test images), the full image is used.

**Assumption under test:** the ViT was trained on **full images**. A crop changes three things:
1. the scale of the car, which looks larger;
2. the context, since the background disappears;
3. for letterbox, the aspect ratio and the grey bands.

The brief warns, rightly, that a full-image classifier may *not* benefit from crops. If C loses even with oracle boxes, the cause is this train/test mismatch, not the idea of cropping. The fair test of crop-then-classify needs a ViT trained on crops; that is decided after this phase.

The *background masked* variant keeps the geometry the ViT was trained on (same framing, same scale) and only removes context. It is the gentlest test of "does the background help or hurt?".

### D: score-level fusion

Both distributions are calibrated first. Without this, the ViT's under-confidence (T_V = 0.57) would give it too little weight in any rule based on probabilities.

1. **Linear pool (weighted averaging):**

   p = w·p_Y + (1 − w)·p_V

   It never assigns a class less than the mean probability of the two models. It is robust when one model is badly wrong, but it tends to be under-confident.
2. **Log-linear pool (calibrated logit fusion):**

   p ∝ p_Y^w · p_V^(1−w) = softmax( (w·log p_Y + (1−w)·log p_V) / T_D )

   It is a weighted product of experts: a class needs support from both models. A second temperature T_D re-calibrates the product.

   Compatibility of logits: log p_Y and log p_V are both log-probabilities after calibration. This makes them comparable even though YOLO's raw scores are sigmoids and the ViT's are softmax logits.
3. **Entropy selection:** take the answer of the model with the lower entropy

   H(p) = −Σ_c p_c log p_c.

   No parameters. Assumption: lower entropy means more likely right. This only holds if both models are calibrated.
4. **Confidence selection:** take the answer of the model with the higher max_c p_c.

Weights: w is chosen on a grid {0, 0.02, …, 1} to minimise the **validation NLL**, and T_D by the same golden-section search as in Phase 1.

Why NLL and not validation accuracy: with 1,215 images, one image is 0.08 points, so accuracy is flat and noisy as a function of w. NLL is a smooth, proper criterion that uses the full distribution.

### E: adaptive inference (YOLO first, the ViT only when needed)

YOLO is about 2× cheaper than the ViT (Phase 1). It runs on every image. The ViT is called only when YOLO's uncertainty u exceeds a threshold τ, and the answer is then the D fusion:

ŷ = argmax p_Y  if u < τ,  else  argmax p_D

Uncertainty signals, all available after YOLO alone:
* u₁ = 1 − max_c p_Y,c (low confidence);
* u₂ = −(p_(1) − p_(2)) (small margin between the two best classes);
* u₃ = number of boxes with score ≥ 0.25. Phase 1 found 63.8 % top-1 when there are several.

For each signal, sweeping τ gives a curve: accuracy against **f**, the fraction of images for which the ViT is called. The expected latency is

E[t] = t_YOLO + f · t_ViT.

The operating point reported as "E" is the smallest f whose **validation** accuracy is within 0.25 points of always fusing (f = 1). Its test accuracy is then read once.

**Which signal is best?** It is measured by how well each signal ranks YOLO's errors before its correct answers: the AUROC for detecting errors. AUROC = P(u_error > u_correct) is computed with the Mann–Whitney rank formula. 0.5 = useless, 1 = perfect.

### Agreement analysis and the oracle
* Agreement rate, and accuracy when the models agree or disagree.
* AUROC of disagreement as an error detector.
* **Oracle selection:** the share of images where at least one model is right (95.65 %, Phase 1). It is an upper bound on any rule that *chooses* between the two answers. It is **not** reachable, because choosing correctly needs the label.

  Fusion can, in principle, also exceed it on images where both are wrong but the right class is 2nd for both, but this is rare.

### Latency of the hybrids

The hybrids are composed from the stages measured in Phase 1 (same 300-image protocol, median ms) and the crop time measured here:
* C: t_YOLO + t_crop + t_ViT (pre + forward + post)
* D: t_YOLO + t_ViT (decode + pre + forward + post). The models run one after the other; running them in parallel on one GPU would not halve this.
* E: t_YOLO + f · t_ViT

These are **estimates**: a sum of medians is not the median of a sum. The direct measurement belongs to Phase 7.

### Failure taxonomy

Each error of a system goes into the first category that applies:
1. **label conflict**: the test image is a duplicated photo (Phase 0);
2. **badge twin**: the same vehicle sold under two brands (Chevrolet Express ↔ GMC Savana, Dodge ↔ Mercedes-Benz Sprinter, Chevrolet Tahoe ↔ GMC Yukon Hybrid);
3. **same model, other version**: same brand and model family, different year or body (e.g. Audi S4 2007 vs 2012);
4. **same brand, other model**;
5. **other brand**.

For C, a **localisation error** (IoU of YOLO's box with the true box < 0.5) is also counted.

### Limitations known in advance
* The validation split was already used to select the checkpoints:
  * YOLO, by box mAP;
  * the ViT, by top-1.

  Fitting temperatures and weights on the same split is slightly optimistic. A separate calibration split would need retraining with a smaller training set.
* There is one checkpoint per model, so all differences are conditional on these two training runs.
* 1,215 validation images cannot distinguish weights or thresholds whose effects are smaller than about 0.5 points.
