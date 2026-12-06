# Latency benchmark

300 test images, batch 1, 50 warm-up images. GPU: NVIDIA GeForce RTX 5070 Laptop GPU. GPU state at start (SM clock, max clock, power, temp, P-state): 1417 MHz, 3090 MHz, 11.90 W, 50, P0

## Batch 1 (ms): median / P95 / SD

| model | precision | decode | pre | forward | post | end-to-end | peak GPU memory (MB) |
|---|---|---|---|---|---|---|---:|
| YOLO11s | fp32 | 0.79 / 5.48 / 2.97 | 0.64 / 1.02 / 0.35 | 7.38 / 10.06 / 2.85 | 0.82 / 1.09 / 0.16 | 10.06 / 15.84 / 4.32 | 127 |
| YOLO11s | fp16 | 0.79 / 5.34 / 2.85 | 0.70 / 1.09 / 0.23 | 10.50 / 17.02 / 6.42 | 0.89 / 1.86 / 0.42 | 14.07 / 22.83 / 7.31 | 110 |
| ViT-B/16 384 | fp32 | 1.75 / 8.33 / 5.37 | 2.62 / 6.26 / 2.21 | 15.93 / 17.10 / 0.69 | 0.26 / 0.37 / 0.06 | 20.76 / 31.51 / 7.86 | 384 |
| ViT-B/16 384 | fp16 | 1.67 / 8.52 / 4.67 | 2.56 / 5.68 / 2.17 | 15.58 / 20.07 / 4.22 | 0.23 / 0.30 / 0.21 | 20.11 / 31.17 / 8.61 | 558 |
| ViT-B/16 384 | bf16 | 1.69 / 8.86 / 4.92 | 2.44 / 5.76 / 2.06 | 12.15 / 18.96 / 4.07 | 0.21 / 0.30 / 0.05 | 18.89 / 31.51 / 8.43 | 559 |

## Forward-pass throughput (images / s; peak memory MB)

| model | precision | batch 1 | batch 8 | batch 32 |
|---|---|---:|---:|---:|
| YOLO11s | fp32 | 140 (127) | 235 (438) | 221 (1544) |
| YOLO11s | fp16 | 130 (115) | 449 (314) | 393 (1262) |
| ViT-B/16 384 | fp32 | 63 (384) | 74 (539) | 75 (1064) |
| ViT-B/16 384 | fp16 | 146 (561) | 240 (671) | 222 (1033) |
| ViT-B/16 384 | bf16 | 173 (563) | 244 (671) | 231 (1033) |

GPU state after each configuration: see latency.json (a falling SM clock means thermal or power throttling).
