# Wildfire Smoke Detection with YOLO

CS 458/658 group project: a single-class (`smoke`) object detector for outdoor wildfire camera images,
fine-tuned from a pretrained YOLO model.

```
code/       dataset prep, label QC, training, evaluation, inference, visualization (see code/README.md)
dataset/    data.yaml, split lists, labels, annotation guide, data-source inventory
model/      train_config.yaml, final best.pt, best_config.yaml, threshold.json
```

## Quick start

```bash
pip install -r code/requirements.txt
python code/prepare_dataset.py --raw ~/Downloads/training                 # site-level train/val split
python code/train.py                                                     # baseline, seed 42
python code/eval.py --weights runs/baseline/weights/best.pt --name baseline
python code/predict.py --source <new_images> --out predictions           # final inference (960 px, conf 0.07)
```

`predict.py` runs the final model at the size it was trained at (960 px) and with the tuned
confidence threshold (0.07), both read from `model/threshold.json`, so no extra flags are needed.

## Dataset images (submitted separately)

**Download the labeled dataset:** [wildfire_smoke_dataset.zip](https://drive.google.com/file/d/12KHbvqwmugaJthxOF1EF-l7B_2A2S2Tt/view?usp=sharing) (Google Drive). Unzip it into the repo root to get `dataset/images/`.

The images are **not in git**: the 145 instructor images are large and come from the course Box folder,
so `dataset/images/` is in `.gitignore`. Only the labels, split lists, manifest and the 15 small
HPWREN smoke-free frames (`dataset/negatives_raw/`) are committed. To hand in the image set:

1. Download the instructor images (Nevadabox link in `dataset/data_source_inventory.md` §2) to e.g. `~/Downloads/training`.
2. Rebuild the exact 160-image dataset and zip it with its labels:

   ```bash
   python code/prepare_dataset.py --raw ~/Downloads/training
   python code/make_dataset_zip.py          # -> wildfire_smoke_dataset.zip (images + labels + splits + data.yaml)
   ```

   The script stops if a label is missing and warns if the count isn't 160 (121 train / 39 val).
3. Upload `wildfire_smoke_dataset.zip` to the team's Box (or Google Drive) folder, share it with the
   instructor (view access, anyone with the link at the university), and paste the link here and in the report:

   **Dataset zip (160 images + labels, splits, data.yaml):** [wildfire_smoke_dataset.zip on Google Drive](https://drive.google.com/file/d/12KHbvqwmugaJthxOF1EF-l7B_2A2S2Tt/view?usp=sharing)

Don't commit the zip or the instructor images to this repo (the zip name is already in `.gitignore`).

Full instructions, experiment commands and output formats: [code/README.md](code/README.md).
