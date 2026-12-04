# ovdbench: car recognition with YOLO11 and a Vision Transformer, plus an open-vocabulary detection benchmark

This repository fine-tunes two very different models on **Stanford Cars**, a dataset with 195 car classes such as *"BMW M3 Coupe 2012"*:

* **YOLO11s**, a detector that predicts a box and a class.
* **ViT-B/16**, a Vision Transformer classifier that predicts one class per image.

Both are compared on the same test images under the same protocol.

It also benchmarks closed-set and open-vocabulary detectors zero-shot on COCO: YOLO11s, YOLO-World, OWLv2 and Grounding DINO.

Everything runs on a single laptop GPU (RTX 5070 Laptop, 8 GB) under native Windows.

---

## 1. Main result: YOLO11s vs ViT-B/16 on Stanford Cars

All three models use the same train and validation split: 15 % of the training images are held out for validation, with seed 0. The best epoch was chosen on validation, and each final model was evaluated **once** on the 8,000 test images. Each test image contains one car, so both models can be scored as classifiers:

* **YOLO11s top-1:** the class of its highest-scoring box. An image with no box counts as wrong.
* **ViT top-1:** the argmax of its output.

| model | params (M) | top-1 % | top-5 % | brand % | box AP | ms / image | train time (h) | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s detector (640 px) | 9.5 | **92.45** | 93.88 | 96.89 | 86.4 | 11.6 | 6.06 | 80 |
| ViT-B/16 classifier (224 px, baseline) | 85.9 | 85.97 | 96.54 | 92.46 | – | 5.7 | 3.75 | 20 |
| ViT-B/16 classifier (384 px, improved) | 86.2 | 91.44 | **98.75** | **97.04** | – | 5.2 | 0.90 | 30 |

![ViT validation curves](results/val_curves.png)

**Per-image comparison: YOLO11s vs the improved ViT**

| | images | share |
|---|---:|---:|
| both correct | 7,060 | 88.25 % |
| only YOLO correct | 336 | 4.20 % |
| only ViT correct | 255 | 3.19 % |
| both wrong | 349 | 4.36 % |
| … of which both predict the same wrong class | 226 | 2.83 % |

* **YOLO11s is slightly better at top-1, and the gap is statistically significant.** McNemar's test on the 591 images where exactly one model is right gives χ² = 10.83 and p = 0.001. YOLO11s does this with 9× fewer parameters, probably because it localises the car and sees it at 640 px.
* **The ViT is better at top-5 and brand accuracy.** When it is wrong, it usually stays close: 65 % of its errors still name the right brand, against 59 % for YOLO. YOLO's top-5 is capped by the number of distinct classes among its boxes, which is usually fewer than 5.
* **The two models make partly different mistakes.** An oracle that picks whichever model is right would reach 95.6 % top-1. This suggests a gain is possible from combining them, for example YOLO to localise and the ViT to classify the crop; this has not been tested yet.
* **Most double failures are the same wrong class** (226 of 349 images). These are likely near-identical classes, such as the same model in consecutive years, or label noise. This has not been checked by hand.

**What changed between the two ViT runs**, all at once:

* the 384 px checkpoint instead of 224 px (576 patches instead of 196);
* layer-wise learning-rate decay of 0.75;
* stochastic depth of 0.1;
* RandAugment;
* MixUp or CutMix on 50 % of batches;
* 30 epochs instead of 20, with an effective batch of 32 (16 × 2 accumulation steps);
* no weight decay on norms, biases and embeddings.

Together these changes raise test top-1 from 85.97 % to 91.44 %. Because they were applied together, this experiment doesn't show how much each one contributes; that would need an ablation.

**Caveats**

* **Speed.** The two timings are not measured under the same protocol, so the ms column is only indicative. The ViT figure is the batch-1 forward pass of an already preprocessed tensor in bf16. The YOLO figure is the full `predict()` in fp32, including preprocessing and NMS.
* **Training time.** The baseline ViT run was about 6× slower per epoch than the improved one (674 s vs 107 s), even though it used smaller images. That run was probably slowed by the laptop's power state, so its training time is not representative.
* **Single runs.** Each result comes from one seed. Seed-to-seed variance was not measured.

## 2. Zero-shot detection on COCO val2017 (5,000 images)

| model | AP | AP50 | AP75 | AP base | AP novel | ms / image |
|---|---:|---:|---:|---:|---:|---:|
| Grounding DINO tiny | 48.5 | 64.4 | 52.9 | 47.5 | 57.4 | 289.2 |
| OWLv2 base | 46.7 | 66.7 | 51.1 | 45.6 | 54.1 | 163.3 |
| YOLO11s (closed-set, trained on COCO) | 45.7 | 62.3 | 49.3 | 44.7 | 52.0 | 12.5 |
| YOLO-World v2 s | 36.8 | 51.3 | 39.9 | 36.0 | 43.1 | 12.9 |

**AP base** and **AP novel** use the standard OV-COCO split: 48 base classes and 17 novel classes. Here the split is only used for reporting. These pretrained models were not trained under the OV-COCO protocol, so "novel" does not mean the model has never seen boxes of those classes. Full table with operating points: [results/coco_zero_shot/coco_val2017.md](results/coco_zero_shot/coco_val2017.md).

---

## Repository layout

```
src/ovdbench/          unified detector wrappers (Ultralytics, Hugging Face), COCO-style evaluation
scripts/
  download_data.py           COCO / LVIS download
  prepare_stanford_cars.py   Stanford Cars → COCO format (+ make, body, year, country per class)
  make_yolo_dataset.py       COCO → YOLO layout, with a validation split taken from train
  train_yolo.py              fine-tune YOLO11s on Stanford Cars
  train_vit.py               fine-tune ViT-B/16 on Stanford Cars
  evaluate.py                run detectors on a dataset, save detections, metrics and timings
  analyze_cars_results.py    YOLO results by brand, country and body type, plus common confusions
  compare_models.py          YOLO vs ViT comparison (table, agreement, McNemar test, curves)
  make_table.py              COCO benchmark table
app/car_detector_app.py      desktop app (PySide6) to try the trained detector on your own images
configs/                     model and dataset definitions
results/                     small result files that are versioned (metrics, histories, figures)
tests/                       unit tests (metrics, post-processing, metadata) + GPU consistency tests
```

Data, weights and raw outputs are not versioned. They are regenerated by the scripts.

## Reproduce

```bash
git clone https://github.com/SamiBoujra/ML.git
cd "ML/car detector"
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .

# Stanford Cars
python scripts/prepare_stanford_cars.py
python scripts/make_yolo_dataset.py --dataset stanford_cars --val-frac 0.15 --seed 0
python scripts/train_yolo.py                     # settings are at the top of each script
python scripts/evaluate.py --dataset stanford_cars_test --models yolo11s_cars
python scripts/analyze_cars_results.py --model yolo11s_cars
python scripts/train_vit.py
python scripts/compare_models.py

# COCO zero-shot benchmark
python scripts/download_data.py coco
python scripts/evaluate.py --dataset coco_val2017 --models yolo11s yolo_world_s owlv2_base gdino_tiny
python scripts/make_table.py --dataset coco_val2017

pytest -m "not gpu"
```

Every run saves its exact settings and software versions next to its metrics. Software used: Python 3.11.9, PyTorch 2.14.1 (CUDA 13.0), transformers 5.25.1, Ultralytics 8.4.226.

**Notes**

* **Stanford Cars source.** The official Stanford URLs have been offline since about 2023, so the data comes from the Hugging Face mirror `naufalso/stanford_cars`. This mirror lacks about 41 images per split compared with the official release. The missing files are recorded by `prepare_stanford_cars.py`.
* **transformers 5.x.** `train_vit.py` sets `USE_HUB_KERNELS=NO`. Otherwise the library queries the Hub on every `train()`/`eval()` switch and can crash with HTTP 429 errors during long runs.
