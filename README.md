# Wildfire Smoke Detection with YOLO

CS 458/658 group project: a single-class (`smoke`) object detector for outdoor wildfire camera images,
fine-tuned from a pretrained YOLO model.

```
code/       dataset prep, label QC, training, evaluation, inference, visualization (see code/README.md)
dataset/    data.yaml, split lists, labels, annotation guide, data-source inventory
model/      train_config.yaml, final best.pt, best_config.yaml, threshold.json
```

## Quick start (teammates: start here)

1. Get the code and install the packages (Python 3.10 to 3.13):

   ```bash
   git clone https://github.com/aannkooss/Data-Mining-Final-Project.git
   cd Data-Mining-Final-Project
   pip install -r code/requirements.txt
   ```

2. Download [wildfire_smoke_dataset.zip](https://drive.google.com/file/d/12KHbvqwmugaJthxOF1EF-l7B_2A2S2Tt/view?usp=sharing) from Google Drive (anywhere on your
   machine, e.g. `~/Downloads`). **Don't unzip it by hand.** Let the script put the images in place and
   write `dataset/data.yaml` for your machine:

   ```bash
   python code/prepare_dataset.py --from-zip ~/Downloads/wildfire_smoke_dataset.zip
   ```

   Expected: `Extracted 160 images ...` then `160 images in manifest, 0 newly copied, 0 missing`.
   (Labels and split lists already come from git; the script only takes the images from the zip.)

3. Run things:

   ```bash
   # Inference with the final model (no dataset needed, works on any folder of images)
   python code/predict.py --source dataset/images/val --out predictions

   # Re-check the final model on the internal val split (needs step 2)
   python code/eval.py --weights model/best.pt --imgsz 960 --name final

   # Retrain (needs step 2; slow on CPU, use a GPU or Colab with --device 0)
   python code/train.py --set imgsz=960 name=exp_imgsz960
   ```

`dataset/data.yaml` shows as modified in `git status` after step 2 because it now holds your local
path. That's expected; don't commit it.

`predict.py` runs the final model at the size it was trained at (960 px) and with the tuned
confidence threshold (0.07), both read from `model/threshold.json`, so no extra flags are needed.

## Dataset images (submitted separately)

**Download the labeled dataset:** [wildfire_smoke_dataset.zip](https://drive.google.com/file/d/12KHbvqwmugaJthxOF1EF-l7B_2A2S2Tt/view?usp=sharing) (Google Drive), then run `python code/prepare_dataset.py --from-zip <path to the zip>` (see Quick start).

The images are **not in git**: the 145 instructor images are large and come from the course Box folder,
so `dataset/images/` is in `.gitignore`. Only the labels, split lists, manifest and the 15 small
HPWREN smoke-free frames (`dataset/negatives_raw/`) are committed. How the zip was built (already done once; only redo it if the image selection changes):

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
