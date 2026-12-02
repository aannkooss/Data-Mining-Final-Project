"""Build the dataset zip for submission (images are not in git).

The instructor's images are too large for git and are kept out of it (.gitignore),
so the labeled image set is handed in as a zip on Box/Drive instead. This script
packs the exact 160 images used for training/validation together with their labels,
split lists and data.yaml, so the zip is self-contained.

Run it after `python code/prepare_dataset.py --raw <folder>` has filled dataset/images/:

    python code/make_dataset_zip.py                      # -> wildfire_smoke_dataset.zip
    python code/make_dataset_zip.py --out ~/Desktop/dataset.zip

Inside the zip:  dataset/images/{train,val}/*.jpg, dataset/labels/{train,val}/*.txt,
dataset/splits/*.txt, dataset/data.yaml
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATASET_DIR, IMAGE_EXTS, REPO_ROOT  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(REPO_ROOT / "wildfire_smoke_dataset.zip"))
    args = ap.parse_args()

    images = sorted(p for p in (DATASET_DIR / "images").rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        sys.exit("dataset/images/ is empty. Run: python code/prepare_dataset.py --raw <instructor images folder>")

    missing = [p for p in images
               if not (DATASET_DIR / "labels" / p.parent.name / f"{p.stem}.txt").exists()]
    if missing:
        sys.exit(f"{len(missing)} image(s) have no label file, e.g. {missing[0].name}. Run code/check_labels.py.")

    extras = [DATASET_DIR / "data.yaml", *sorted((DATASET_DIR / "splits").glob("*.txt"))]
    labels = [DATASET_DIR / "labels" / p.parent.name / f"{p.stem}.txt" for p in images]

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for f in [*images, *labels, *extras]:
            zf.write(f, f.relative_to(REPO_ROOT).as_posix())

    counts = {s: sum(1 for p in images if p.parent.name == s) for s in ("train", "val")}
    print(f"Wrote {out} ({out.stat().st_size / 1e6:.0f} MB): {len(images)} images "
          f"({counts['train']} train, {counts['val']} val) + labels, splits, data.yaml")
    if len(images) < 160:
        print(f"Warning: expected 160 images, found {len(images)}. Re-run prepare_dataset.py with --raw "
              "pointing at the full instructor image folder before submitting.")
    elif len(images) > 160:
        print(f"Warning: expected 160 images, found {len(images)}. Re-run prepare_dataset.py with "
              "--move-extra to drop images that are no longer picked.")


if __name__ == "__main__":
    main()
