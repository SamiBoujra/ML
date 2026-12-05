# Car model recognition: YOLO11 detector vs Vision Transformer classifier

This project fine-tunes two very different models to recognise the exact car model in a photo. It uses **Stanford Cars**, a dataset of 195 classes such as *"BMW M3 Coupe 2012"*. The two models are:

| | YOLO11s | ViT-B/16 |
|---|---|---|
| Type | object **detector** (convolutional) | image **classifier** (transformer) |
| Output | a box and a class for every car | one class for the whole image |
| Parameters | 9.5 M | 86 M |
| Pretrained on | COCO (detection) | ImageNet-21k, fine-tuned on ImageNet-1k (classification) |

Both models are trained and tested on the same images under the same protocol, and then compared image by image. A desktop app shows both predictions side by side on any photo.

Everything runs on a single laptop GPU (RTX 5070 Laptop, 8 GB) under native Windows.

![Desktop app: both models on the same photo](results/figures/app_screenshot.png)

## Results

The same train and validation split is used for every model: 15 % of the training images are held out for validation, with seed 0. The best epoch was chosen on validation, and each final model was evaluated **once** on the 8,000 test images. Each test image contains one car, so both models are also scored as classifiers:

* **YOLO top-1:** the class of its highest-scoring box. An image with no box counts as wrong.
* **ViT top-1:** the argmax of its output.

| model | params (M) | top-1 % | top-5 % | brand % | box AP | ms / image | train time (h) | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s detector (640 px) | 9.5 | **92.45** | 93.88 | 96.89 | 86.4 | 11.2 | 6.06 | 80 |
| ViT-B/16 classifier (224 px, baseline) | 85.9 | 85.97 | 96.54 | 92.46 | – | 5.7 | 3.75 | 20 |
| ViT-B/16 classifier (384 px, improved) | 86.2 | 91.44 | **98.75** | **97.04** | – | 5.2 | 0.90 | 30 |

![Accuracy of the three models](results/figures/model_comparison.png)

### Image-by-image comparison (YOLO11s vs improved ViT)

![Which model is right on each test image](results/figures/agreement.png)

| | images | share |
|---|---:|---:|
| both correct | 7,060 | 88.25 % |
| only YOLO correct | 336 | 4.20 % |
| only ViT correct | 255 | 3.19 % |
| both wrong | 349 | 4.36 % |
| … of which both predict the same wrong class | 226 | 2.83 % |

* **YOLO11s is slightly better at top-1, and the gap is statistically significant.** McNemar's test on the 591 images where exactly one model is right gives χ² = 10.83 and p = 0.001. YOLO does this with 9× fewer parameters, probably because it localises the car and sees it at 640 px.
* **The ViT is better at top-5 and brand accuracy.** When it is wrong, it usually stays close: 65 % of its errors still name the right brand, against 59 % for YOLO. YOLO's top-5 is capped by the number of distinct classes among its boxes, which is usually fewer than 5.
* **The two models make partly different mistakes.** An oracle that picks whichever model is right would reach 95.6 % top-1. This suggests a gain is possible from combining them, for example YOLO to localise and the ViT to classify the crop; this has not been tested yet.
* **Most double failures are the same wrong class** (226 of 349 images). These are likely near-identical classes, such as the same model in consecutive years, or label noise. This has not been checked by hand.

### Examples

Random test images from each group. The blue box is YOLO's best detection.

![Example predictions of both models](results/figures/examples.png)

### Accuracy by brand

The hardest brands for both models are those with many similar models, such as Audi, Chevrolet and Bugatti. Brands with few test images (in brackets) have noisy percentages.

<p align="center"><img src="results/figures/accuracy_by_brand.png" width="620" alt="Top-1 accuracy by brand"></p>

### Training

![Training curves](results/figures/training_curves.png)

### What improved the ViT

The second ViT run changed all of the following at once:

* the 384 px checkpoint instead of 224 px (576 patches instead of 196);
* layer-wise learning-rate decay of 0.75;
* stochastic depth of 0.1;
* RandAugment;
* MixUp or CutMix on 50 % of batches;
* 30 epochs instead of 20, with an effective batch of 32 (16 × 2 accumulation steps);
* no weight decay on norms, biases and embeddings.

Together these changes raise test top-1 from 85.97 % to 91.44 %. Because they were applied together, this experiment doesn't show how much each one contributes; that would need an ablation.

### Caveats

* **Speed.** The two timings use different protocols, so the ms column is only indicative. The ViT figure is the batch-1 forward pass of an already preprocessed tensor in bf16. The YOLO figure is the full `predict()` in fp32, including preprocessing and NMS.
* **Training time.** The baseline ViT run was about 6× slower per epoch than the improved one (674 s vs 107 s), even though it used smaller images. That run was probably slowed by the laptop's power state, so its training time is not representative.
* **Single runs.** Each result comes from one seed. Seed-to-seed variance was not measured.

## Desktop app

[app/car_detector_app.py](app/car_detector_app.py) opens a window where you can drop or open any photo (screenshot at the top of this page):

* **YOLO11s** (blue) draws its boxes and lists its detections with confidence bars.
* **ViT-B/16** (orange) gives its top-5 for the whole image with probability bars.
* Both cards show the brand, country, body type and year of their answer.
* A verdict badge says whether the two models agree, agree only on the brand, or disagree.
* "Models…" loads other YOLO weights or another ViT run.

Both are closed-set models: a car outside the 195 classes, such as any car newer than 2012, still gets one of those names, and that name is wrong.

## Project structure

```
src/cardetector/              shared code
    cars_meta.py                  parse class names into make / model / body / year / country
    dataset.py                    COCO-format dataset loader
    detector.py                   YOLO wrapper used for evaluation
    inference.py                  run the detector over a dataset (with per-image timing)
    metrics.py                    box AP (pycocotools) + precision / recall operating points
    env.py                        logging and environment capture
scripts/                      the pipeline, in order
    prepare_dataset.py            Stanford Cars parquet → images + COCO annotations
    make_splits.py                train / val split + YOLO layout
    analyze_dataset.py            dataset statistics and figures
    train_yolo.py                 fine-tune YOLO11s
    evaluate_yolo.py              box AP and timings on the test set
    analyze_yolo_results.py       YOLO accuracy by brand / country / body type, common confusions
    train_vit.py                  fine-tune ViT-B/16 (validation every epoch, test once at the end)
    compare_models.py             comparison table, image-by-image agreement, McNemar test
    make_figures.py               all result figures (results/figures/)
app/car_detector_app.py       desktop app (PySide6)
results/
    figures/                      result figures shown in this README
    data/                         metrics, training histories and comparison tables (JSON / CSV)
tests/                        unit tests (metrics, class-name parsing)
```

Data, weights and raw outputs (`data/`, `outputs/`) are not versioned. The scripts regenerate them.

## Reproduce

```bash
git clone https://github.com/SamiBoujra/ML.git
cd "ML/car detector"
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements.txt
pip install -e .
```

1. Download the parquet files of the Hugging Face dataset `naufalso/stanford_cars` into `data/stanford_cars/parquet/`.
2. Run the scripts in order. Every script runs with its default settings, so each one can also be started with VS Code's "Run Python File" button. The training and evaluation scripts keep their settings in a `SETTINGS` block at the top.

```bash
python scripts/prepare_dataset.py
python scripts/make_splits.py
python scripts/analyze_dataset.py
python scripts/train_yolo.py
python scripts/evaluate_yolo.py
python scripts/analyze_yolo_results.py
python scripts/train_vit.py
python scripts/compare_models.py
python scripts/make_figures.py
python app/car_detector_app.py
pytest
```

Every run saves its exact settings and software versions next to its metrics. Software used: Python 3.11.9, PyTorch 2.14.1 (CUDA 13.0), transformers 5.25.1, Ultralytics 8.4.226.

## Notes

* **Data source.** The official Stanford URLs have been offline since about 2023. The Hugging Face mirror used here lacks about 41 images per split compared with the official release.
* **transformers 5.x.** `train_vit.py` and the app set `USE_HUB_KERNELS=NO`. Otherwise the library queries the Hub on every `train()`/`eval()` switch and can crash with HTTP 429 errors during long runs.
* **Licence.** Ultralytics (YOLO11) is AGPL-3.0. Stanford Cars is for non-commercial research use.
