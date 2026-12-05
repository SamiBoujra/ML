# Phase 1: standardised evaluation framework

Goal: one protocol, one set of test images and one implementation of every metric for all present and future models. No model is retrained.

## Run

```bash
python scripts/export_predictions.py   # ~15-20 min, GPU: logits, features, YOLO score vectors (outputs/predictions/)
python scripts/evaluate_models.py      # ~2 min, CPU: results/phase1/metrics.md, metrics.json, per_class.csv, figures
python scripts/benchmark_latency.py    # ~10 min, GPU: results/phase1/latency.md, latency.json
pytest                                 # metric unit tests
```

Before the benchmark, plug the laptop in and use the same Windows power mode as for the other runs.

| file | role |
|---|---|
| [src/cardetector/evaluation.py](../src/cardetector/evaluation.py) | every metric, numpy only, unit-tested in [tests/test_evaluation.py](../tests/test_evaluation.py) |
| [src/cardetector/models.py](../src/cardetector/models.py) | loads the ViT with its evaluation preprocessing; YOLO with access to its class scores before NMS |
| [src/cardetector/duplicates.py](../src/cardetector/duplicates.py) | defines the "clean" test subset from the Phase 0 audit |
| [scripts/export_predictions.py](../scripts/export_predictions.py) | one inference pass per model and split; per-image outputs and times |
| [scripts/evaluate_models.py](../scripts/evaluate_models.py) | metrics, intervals, tests, tables, figures |
| [scripts/benchmark_latency.py](../scripts/benchmark_latency.py) | controlled latency and throughput |

The export was checked on the first test images. The ViT's argmax matches the saved `test_predictions.csv`, and YOLO's top class and score match the saved `detections.json`. The full run reports both checks for every image.

## 1. Protocol

**Test sets.**
* *Full* uses all 8,000 test images, so the results are comparable with earlier numbers.
* *Clean* removes every test image whose photo also appears elsewhere: in train, in val, or as another test file, with an identical file or a visually confirmed near-duplicate (Phase 0). These images either leak training data or carry contradictory labels, so they measure memorisation and label noise, not recognition.

The training set is not changed, so the existing checkpoints remain valid baselines.

**Model output.** For each image the protocol uses a score vector over the C = 195 classes and one predicted class.
* *ViT:* the vector is the logits z ∈ ℝ^C.
* *YOLO:* the model outputs boxes. For each candidate box (anchor a), the head produces C **independent sigmoid** scores s_a,c ∈ (0, 1). After NMS, Ultralytics keeps only the best class of each box.

  The protocol keeps the highest-scoring box: the anchor a\* = argmax_a max_c s_a,c, which NMS always keeps. Its full vector s_a\* is read from the head before NMS. This single vector gives the prediction, the top-k ranking and the confidence.

  **Other boxes are never used as extra hypotheses.** A second box is a second guess about a different region, usually the same car slightly shifted, not a second guess about the same car. Phase 0 showed that counting them made YOLO's "top-5" mostly a top-1.
* *No box:* if no box reaches the evaluation threshold 0.001, YOLO gives no prediction. The image counts as wrong for every top-k metric and gets the uniform distribution 1/C for NLL and Brier score. In other words, the model abstained: it gets no credit and no extra penalty beyond the uniform score.
* *Several boxes:* the image is still scored on the top box only. The script reports how many images have more than one box with score ≥ 0.25, and the top-1 accuracy on those images.

**From YOLO scores to probabilities.** Sigmoid scores do not sum to 1. They are converted with

&nbsp;&nbsp;&nbsp;&nbsp;P_c = softmax_c( logit(s_c) / T ),  logit(s) = log(s / (1 − s)).

* *Assumption:* the inverse-sigmoid values behave like classifier logits.
* *Justification:* YOLO's classification loss is a per-class binary cross-entropy, so logit(s_c) is the model's log-odds that class c is present. The softmax makes the classes compete.
* *Limitation:* this is a modelling choice, not something YOLO was trained to produce. The script therefore also reports the ECE of the raw box score, the number Ultralytics displays.

**Temperature T** is fitted on the validation split and never on test. T = 1 is reported too.

## 2. Accuracy metrics

Notation: N images, y_i the true class, ŷ_i the prediction, S_i the score vector.

| metric | definition | what it says | limitation |
|---|---|---|---|
| top-k | (1/N) Σ 1[y_i ∈ k highest entries of S_i] | is the answer among k guesses about the same object | depends only on the ranking; top-k with large k rewards models that keep similar classes close |
| balanced accuracy | (1/C) Σ_c recall_c | accuracy if every class counted equally | here close to top-1: the test set is only mildly unbalanced (24 to 68 images per class) |
| precision_c, recall_c | TP_c / (TP_c + FP_c), TP_c / (TP_c + FN_c) | recall: the share of class-c cars that are found. Precision: how often a "class c" prediction is right | about 41 images per class, so one image changes recall by about 2.4 points; per-class numbers are noisy |
| macro F1 | (1/C) Σ_c 2 P_c R_c / (P_c + R_c) | per-class trade-off, then averaged with equal class weights | F1 ignores true negatives; a class never predicted gets P = 0 by convention |
| weighted F1 | Σ_c (n_c / N) F1_c | the same, weighted by class frequency | close to accuracy when classes are balanced |
| brand accuracy | 1[make(ŷ) = make(y)] | is the error a "near miss" (same brand)? | brands have very different numbers of classes: Chevrolet 22, Tesla 1 |
| confusion matrix | counts (true class, predicted class), plus a "no prediction" column | which classes are confused | 195 × 195 is unreadable; it is saved as CSV, and the figure shows brand-level errors |

## 3. Probabilistic metrics and calibration

Accuracy uses only the argmax. These metrics ask whether **the probabilities themselves** are right, which Phase 2 (fusion, adaptive inference) and Phase 4 (rejecting unknown cars) depend on.

* **NLL** = −(1/N) Σ log P_i,y_i.
  * It is a *strictly proper* scoring rule: its expected value is minimised only by the true conditional distribution.
  * It punishes confident errors without bound. One wrong answer with P(y) = 10⁻⁶ costs 13.8, as much as about 20 correct answers at P = 0.5.
  * So it is sensitive to a few very confident mistakes, which can include the mislabelled duplicates.
* **Brier score** = (1/N) Σ_i Σ_c (P_i,c − 1[c = y_i])².
  * It is also strictly proper, but bounded: between 0 and 2.
  * It is less dominated by rare confident errors than NLL.
* **Reliability diagram and ECE.**
  * The images are grouped into B = 15 equal-width bins of top-1 confidence.
  * In each bin, accuracy is compared with mean confidence.
  * ECE = Σ_b (n_b / N) |acc_b − conf_b|. MCE is the largest gap over non-empty bins.
  * A curve below the diagonal means over-confidence.
  * Limitations:
    1. ECE looks only at the top class.
    2. It depends on the binning. With most images above 0.9 confidence, a few bins carry almost all the weight.
    3. Its estimator is biased upwards when bins contain few images.
    4. A model that always outputs its average accuracy as confidence has ECE ≈ 0 and is useless.

    ECE is therefore always reported next to NLL and Brier, never alone.
* **Temperature scaling.** P = softmax(z / T), with a single T > 0 that minimises the validation NLL.
  * Dividing all logits by the same positive number never changes their order, so **accuracy and top-k are unchanged**. Only confidence changes.
  * T > 1 softens over-confident models; T < 1 sharpens under-confident ones.
  * Why under-confidence is expected for the ViT: it was trained with label smoothing (0.1) and MixUp/CutMix, and both teach the network never to put all its mass on one class. So T < 1 is expected for it.
  * NLL(softmax(z/T)) is convex in 1/T, so the search on log T is well-posed.
  * Limitation: one parameter cannot fix class-dependent miscalibration.

## 4. Uncertainty of the estimates

* **Wilson interval** for a proportion k/n:

  (p̂ + z²/2n ± z √(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n).

  Its coverage is closer to 95 % than p̂ ± 1.96 √(p̂(1−p̂)/n) when p̂ is near 1.
* **Percentile bootstrap.**
  1. Resample the test images with replacement.
  2. Recompute the statistic on each resample.
  3. Take the 2.5th and 97.5th percentiles.

  This is used for macro F1, where no closed-form interval exists, and for the YOLO − ViT difference. **Paired** means that both models are evaluated on the same resampled images. The difference then does not include the variation in image difficulty that both models share, which is why a paired interval is much narrower than the two separate intervals.
* **McNemar test.**
  * b = images that only model A gets right; c = images that only model B gets right.
  * Under H₀ (equal accuracy), b ~ Binomial(b + c, ½). The exact two-sided p-value is min(1, 2 P(X ≤ min(b, c))).
  * The images both models get right, or both get wrong, carry no information about which model is better, so they are ignored.

**Assumption of all three methods:** the test images are independent draws from the target distribution, and **the models are fixed**. Two consequences:
* Duplicates weaken the independence assumption slightly, which is one more reason to report the clean subset.
* None of these intervals includes training randomness: another seed gives another model. That needs the multi-seed runs of Phase 3.

**Oracle selection** is the share of images that at least one of the two models gets right. It is an upper bound for any rule that picks one model's answer per image, and only reachable if the true label is known. It is not an ensemble result.

## 5. Latency

| rule | why |
|---|---|
| same images (300 random test images, seed 0), same GPU, same process | removes differences in image size and content |
| JPEG bytes loaded in RAM before timing; decoding timed separately | disk speed is not part of the model |
| warm-up (50 images) for each configuration | the first calls include cuDNN autotuning, memory allocation and GPU clock ramp-up |
| `torch.cuda.synchronize()` around every timed stage | GPU calls are asynchronous; without it, only the kernel launch time is measured |
| stages decode / pre / forward / post / end-to-end, each reported as median, P95 and SD | the median is robust to Windows hiccups; P95 is what a user notices; SD shows instability |
| fp32 for both and fp16 for both, plus the ViT in bf16 | a comparison at different precisions measures the precision, not the model |
| throughput for batches 1 / 8 / 32 (forward pass only) and peak memory | batch-1 latency and batched throughput answer different questions: interactive app vs offline processing |
| GPU clock, power and temperature recorded | laptop GPUs change clock with temperature and power state, so two runs are only comparable at the same state |

Limitations:
* Peak memory is what PyTorch allocates for tensors. It does not include the CUDA context, which takes a few hundred MB.
* YOLO's batched throughput uses a fixed 640 × 640 input. At batch 1, the letterbox keeps the aspect ratio, e.g. 640 × 448.
* The results are valid for this laptop only.

From the 20-image check run: at batch 1, both models spend part of the time with the GPU waiting for the CPU (Python, decoding). The ViT forward pass at batch 1 is therefore much slower than the batch-8 throughput would suggest. The full run will show how large this effect is. I'm not interpreting it before then.

## 6. What to send me after running

* `results/phase1/metrics.md`
* `results/phase1/latency.md`
* the last lines printed by `export_predictions.py`: the number of images where YOLO's top box before and after NMS agree, for test and val

I will interpret the results only after seeing them. Phase 2 starts only after that.
