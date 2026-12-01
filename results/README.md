# Results: baseline, controlled experiments, model-size study

All runs: seed 42, same site-level split (121 train / 39 val), `model/train_config.yaml` with one change each.
Trained on an Apple M5 Pro (24 GB, MPS), Python 3.12.7, torch 2.15.0, ultralytics 8.4.218, macOS 26.6.
Val = 39 images, 35 smoke boxes, 5 smoke-free images. P/R/F1 at each run's max-F1 threshold (IoU 0.5).

| Run | Change vs baseline | mAP50-95 | AP50 | P | R | F1 | Thr | Smoke imgs found | Clean imgs w/ false alarm | ms/img MPS | ms/img CPU | Train min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline | yolo26n, 640 px | 0.232 | 0.476 | 0.643 | 0.514 | 0.571 | 0.17 | 23/34 | 0/5 | 7.5 | 15.1 | 5.0 |
| exp_imgsz960 | imgsz 960 | **0.364** | **0.684** | 0.758 | **0.714** | **0.735** | 0.07 | 26/34 | 1/5 | 7.5 | – | 10.0 |
| exp_aug | mosaic 0.5, hsv_v 0.6 | 0.283 | 0.593 | **0.950** | 0.543 | 0.691 | 0.25 | 20/34 | 0/5 | 6.8 | – | 6.2 |
| size_yolo26s | yolo26s | 0.239 | 0.431 | 0.762 | 0.457 | 0.571 | 0.17 | 20/34 | 0/5 | 8.1 | 31.5 | 5.0 |
| size_yolo26m | yolo26m, **batch 8*** | 0.236 | 0.494 | 0.708 | 0.486 | 0.576 | 0.22 | 21/34 | 0/5 | 8.0 | 69.3 | 15.0 |

\* yolo26m at batch 16 needed ~18.7 GB and swapped heavily on the 24 GB Mac (~400 s/epoch); it was stopped after
6 epochs (kept as `runs/_aborted_swap_size_yolo26m_batch16`) and rerun with batch 8. All other settings match.
Baseline and yolo26s early-stopped (patience 20) at epochs 53 and 45.

**Final model:** `exp_imgsz960` (best val mAP50-95, the hidden-set ranking metric) → `model/best.pt`,
`model/best_config.yaml`, `model/threshold.json` (conf 0.07, max F1 on val). Use `--imgsz 960` with eval/predict.
Re-evaluating these weights on a Linux CPU (`eval/exp_imgsz960_linux_cpu`) gives identical metrics.
A final retrain may follow once the independent 10% QC labels are compared.

## Layout
- `runs/<run>/` — `args.yaml`, `run_info.json` (config, seed, versions, hardware, train time), per-epoch `results.csv`, `results.png`
- `eval/<run>/` — `metrics.json`, `threshold_sweep.csv`, `per_image.csv`, `boxes.csv`, PR/F1 curves; `<run>_cpu/` = CPU latency
- `figures/experiment_comparison.{png,md}` — comparison chart and table
- `figures/errors_final_exp_imgsz960/`, `figures/errors_baseline/` — false positives, missed smoke, good detections (images downscaled to 1600 px) plus contact sheets
- `logs/` — full training console logs
