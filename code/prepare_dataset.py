"""Copy the selected instructor images into a YOLO folder layout.

Reads dataset/selection_manifest.csv and copies each picked image from the
raw download folder into dataset/images/{train,val}/, renamed with its fire
event id as a prefix (E07_1644862570_+02040.jpg) so that files from the same
sequence sort together while labeling. Also writes dataset/data.yaml with
absolute paths and creates the empty labels/ folders.

Usage (from the repo root):
    python code/prepare_dataset.py --raw ~/Downloads/training             # from the instructor download
    python code/prepare_dataset.py --from-zip ~/Downloads/wildfire_smoke_dataset.zip   # from the team's zip

--from-zip takes the zip built by code/make_dataset_zip.py (shared on Google
Drive, link in README.md), extracts only its images into dataset/images/
(labels and splits are already in the project folder), and writes data.yaml for this machine.

If dataset/images/ holds images that are no longer in the manifest (for
example after the selection was trimmed), the script lists them. Add
--move-extra to move them, and any label files they have, into
dataset/unused/ instead of deleting them.

Smoke-free images added with code/add_negatives.py (role negative_external)
are not in the instructor folder. They are read from dataset/negatives_raw/
(committed in the repo) or from --neg-raw if given; their empty label files
are recreated if missing.

The raw images are never modified. Nothing is deleted.
"""
import argparse
import csv
import shutil
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DATASET = REPO / "dataset"


def extract_images(zip_path: Path, out: Path) -> int:
    """Extract dataset/images/{train,val}/* from the team zip into <out>/images/."""
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for name in zf.namelist():
            parts = Path(name).parts
            if len(parts) != 4 or parts[:2] != ("dataset", "images") or parts[2] not in ("train", "val"):
                continue  # labels and splits are already in the project; data.yaml is rewritten below
            dst = out / "images" / parts[2] / parts[3]
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as fsrc, open(dst, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst)
            n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--raw", help="folder with the instructor's raw .jpg files")
    src.add_argument("--from-zip", help="wildfire_smoke_dataset.zip from code/make_dataset_zip.py")
    ap.add_argument("--out", default=str(DATASET), help="dataset root (default: dataset/)")
    ap.add_argument("--neg-raw", help="folder given to add_negatives.py (default: dataset/negatives_raw)")
    ap.add_argument("--move-extra", action="store_true",
                    help="move images/labels not in the manifest into <out>/unused/")
    args = ap.parse_args()

    out = Path(args.out).expanduser().resolve()
    raw = Path(args.raw).expanduser().resolve() if args.raw else None
    if args.from_zip:
        extracted = extract_images(Path(args.from_zip).expanduser(), out)
        print(f"Extracted {extracted} images from {args.from_zip} into {out / 'images'}")
    rows = list(csv.DictReader(open(DATASET / "selection_manifest.csv", newline="")))

    if args.neg_raw:
        neg_raw = Path(args.neg_raw).expanduser().resolve()
    elif (DATASET / "negatives_raw").is_dir():
        neg_raw = DATASET / "negatives_raw"  # smoke-free frames committed in the repo
    else:
        neg_raw = None
    missing = []
    copied = skipped_neg = 0
    for split in ("train", "val"):
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
    for r in rows:
        external = r["role"] == "negative_external"
        dst = out / "images" / r["split"] / r["dataset_file"]
        if external:
            label = out / "labels" / r["split"] / (Path(r["dataset_file"]).stem + ".txt")
            if not label.exists():
                label.write_text("")  # smoke-free image: empty label file
            if dst.exists():
                continue
            if neg_raw is None:
                skipped_neg += 1
                continue
        if dst.exists():
            continue
        src_dir = neg_raw if external else raw
        src = src_dir / r["source_file"] if src_dir else None
        if src is None or not src.exists():
            missing.append(r["source_file"])
            continue
        shutil.copy2(src, dst)
        copied += 1

    wanted = {(r["split"], r["dataset_file"]) for r in rows}
    extra = sorted(p for split in ("train", "val") for p in (out / "images" / split).glob("*")
                   if p.is_file() and (split, p.name) not in wanted)
    moved = 0
    for img in extra:
        split = img.parent.name
        if args.move_extra:
            for src, kind in ((img, "images"), (out / "labels" / split / (img.stem + ".txt"), "labels")):
                if src.exists():
                    dst = out / "unused" / kind / split / src.name
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(src), str(dst))
            moved += 1

    (out / "data.yaml").write_text(
        "# Generated by code/prepare_dataset.py\n"
        f"path: {out}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: smoke\n"
    )
    print(f"{len(rows)} images in manifest, {copied} newly copied, {len(missing)} missing")
    if skipped_neg:
        print(f"{skipped_neg} added negative images are not in dataset/images yet. "
              "Re-run with --neg-raw <folder given to add_negatives.py> to copy them.")
    if extra and args.move_extra:
        print(f"Moved {moved} images that are no longer selected (and their labels) into {out / 'unused'}")
    elif extra:
        print(f"{len(extra)} images in {out / 'images'} are no longer in the manifest. "
              "Re-run with --move-extra to move them into dataset/unused/.")
    if missing:
        where = "--raw folder" if raw else "zip"
        print(f"Missing from {where}:", *missing[:20], sep="\n  ")
        sys.exit(1)


if __name__ == "__main__":
    main()
