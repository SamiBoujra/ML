| model | params (M) | top-1 % | top-5 % | brand % | box AP | ms / image | train time (h) | epochs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s detector (640 px) | 9.5 | 92.45 | 93.88 | 96.89 | 86.4 | 11.2 | 6.06 | 80 |
| ViT-B/16 classifier (224 px, vit_b16_cars) | 85.9 | 85.97 | 96.54 | 92.46 | - | 5.7 | 3.75 | 20 |
| ViT-B/16 classifier (384 px, vit_b16_384_improved) | 86.2 | 91.44 | 98.75 | 97.04 | - | 5.2 | 0.90 | 30 |

Per-image agreement (YOLO11s vs vit_b16_384_improved, 8000 test images):

| | images | share |
|---|---:|---:|
| both correct | 7060 | 88.25 % |
| only yolo correct | 336 | 4.20 % |
| only vit correct | 255 | 3.19 % |
| both wrong | 349 | 4.36 % |
| both wrong same class | 226 | 2.83 % |

Oracle top-1 (at least one model right): 95.64 %
Wrong predictions with the right brand: YOLO 58.77 %, ViT 65.40 %
McNemar test on top-1 (YOLO vs ViT): chi2 = 10.83, p = 0.0010
