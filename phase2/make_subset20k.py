#!/usr/bin/env python3
"""Build the frozen 20k subset of COCO train2017 (Phase-2 Option B).

Frozen protocol (stated verbatim in the thesis):
  * sampling unit = images, uniform, random.Random(seed).sample over SORTED ids
  * the sampled list is written to IMAGES_SAMPLED.txt (the manifest). The
    manifest is the frozen artifact: if it already exists, this script never
    re-samples — it resumes extraction/labels for exactly those images.
  * images are extracted SELECTIVELY from train2017.zip (~3 GB out, no 19 GB
    unpack): peak disk = zip + subset.
  * labels = YOLO detection txt (class x_c y_c w h, normalized); COCO
    category ids are remapped to contiguous 0..79; iscrowd annotations and
    degenerate boxes are skipped; images left without boxes count as
    background (ultralytics handles missing txt as background).
  * validation stays the FULL val2017 (5000 images): the Phase-2 evaluation
    protocol is identical to Phase 1; only training data is the subset.

Usage (from ~/master_thesis):
  python phase2/make_subset20k.py \
      --zip data/raw_data/downloads/train2017.zip \
      --ann <path/to>/instances_train2017.json \
      --out data/subset20k --n 20000 --seed 20261023
Writes: <out>/images/train, <out>/labels/train, <out>/IMAGES_SAMPLED.txt,
        coco_train20k.yaml (project root, val -> data/raw_data/images/val2017)
"""
import argparse
import json
import random
import zipfile
from pathlib import Path


def load_annotation_index(annotation_path):
    """Return (image_info_by_id, annotations_by_image_id, id_to_class_index, names)."""
    with open(annotation_path, encoding="utf-8") as annotation_file:
        coco = json.load(annotation_file)
    image_info_by_id = {image["id"]: image for image in coco["images"]}
    annotations_by_image_id = {}
    for annotation in coco["annotations"]:
        if annotation.get("iscrowd", 0) == 1:
            continue
        box_x, box_y, box_w, box_h = annotation["bbox"]
        if box_w <= 1 or box_h <= 1:      # degenerate box filter (convert_coco parity)
            continue
        annotations_by_image_id.setdefault(annotation["image_id"], []).append(
            (annotation["category_id"], box_x, box_y, box_w, box_h))
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    id_to_class_index = {c["id"]: i for i, c in enumerate(categories)}
    names = [c["name"] for c in categories]
    return image_info_by_id, annotations_by_image_id, id_to_class_index, names


def frozen_sample(image_ids, n, seed, manifest_path):
    """Return the frozen sample; create the manifest once, never re-sample."""
    if manifest_path.exists():
        manifest = sorted(manifest_path.read_text().split())
        print(f"[subset] manifest found: using the FROZEN {len(manifest)} ids "
              f"from {manifest_path} (no re-sampling)")
        return [int(stem) for stem in (m.split(".")[0] for m in manifest)]
    sampled = sorted(random.Random(seed).sample(sorted(image_ids), n))
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text("\n".join(f"{i:012d}.jpg" for i in sampled) + "\n")
    print(f"[subset] sampled {len(sampled)} images (seed={seed}) -> manifest {manifest_path}")
    return sampled


def extract_images_selectively(zip_path, sampled_ids, images_dir):
    """Extract only the sampled members from train2017.zip (idempotent)."""
    images_dir.mkdir(parents=True, exist_ok=True)
    missing, extracted, already = [], 0, 0
    with zipfile.ZipFile(zip_path) as zip_file:
        for image_id in sampled_ids:
            member = f"train2017/{image_id:012d}.jpg"
            destination = images_dir / f"{image_id:012d}.jpg"
            if destination.exists() and destination.stat().st_size > 0:
                already += 1
                continue
            try:
                with zip_file.open(member) as source, open(destination, "wb") as target:
                    target.write(source.read())
                extracted += 1
            except KeyError:
                missing.append(member)
    print(f"[subset] images: extracted={extracted}, already-present={already}, "
          f"missing-in-zip={len(missing)}")
    if missing:
        print(f"[subset] WARNING first missing members: {missing[:5]}")
    return len(missing)


def write_labels(sampled_ids, image_info_by_id, annotations_by_image_id,
                 id_to_class_index, labels_dir):
    """Write one YOLO detection txt per sampled image (5-column, normalized)."""
    labels_dir.mkdir(parents=True, exist_ok=True)
    n_written, n_boxes, n_background = 0, 0, 0
    for image_id in sampled_ids:
        info = image_info_by_id[image_id]
        width, height = info["width"], info["height"]
        boxes = annotations_by_image_id.get(image_id, [])
        if not boxes:
            n_background += 1
            continue
        lines = []
        for category_id, box_x, box_y, box_w, box_h in boxes:
            class_index = id_to_class_index[category_id]
            x_center = (box_x + box_w / 2) / width
            y_center = (box_y + box_h / 2) / height
            lines.append(f"{class_index} {x_center:.6f} {y_center:.6f} "
                         f"{box_w / width:.6f} {box_h / height:.6f}")
        (labels_dir / f"{image_id:012d}.txt").write_text("\n".join(lines) + "\n")
        n_written += 1
        n_boxes += len(lines)
    print(f"[subset] labels: files={n_written}, boxes={n_boxes}, "
          f"background-images={n_background}")


def write_dataset_yaml(yaml_path, subset_root, val_images_path, names):
    """Write coco_train20k.yaml: subset train + FULL val2017 val."""
    yaml_path.write_text(
        f"# COCO train20k frozen subset (Phase-2 Option B)\n"
        f"# Generated by phase2/make_subset20k.py — do not edit by hand.\n"
        f"path: {subset_root.resolve()}\n"
        f"train: images/train\n"
        f"val: {Path(val_images_path).resolve()}\n"
        f"nc: {len(names)}\n"
        f"names: {names}\n", encoding="utf-8")
    print(f"[subset] dataset yaml -> {yaml_path}")


def main():
    parser = argparse.ArgumentParser(description="Build the frozen COCO train20k subset")
    parser.add_argument("--zip", required=True, help="train2017.zip (18 GB, not unpacked fully)")
    parser.add_argument("--ann", required=True, help="instances_train2017.json")
    parser.add_argument("--out", default="data/subset20k")
    parser.add_argument("--n", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261023)
    parser.add_argument("--yaml-out", default="coco_train20k.yaml")
    parser.add_argument("--val-images", default="data/raw_data/images/val2017")
    args = parser.parse_args()

    if not Path(args.zip).exists():
        raise SystemExit(f"[subset] zip not found: {args.zip} (download it first)")
    if not Path(args.ann).exists():
        raise SystemExit(f"[subset] annotation json not found: {args.ann}")

    subset_root = Path(args.out)
    image_info_by_id, annotations_by_image_id, id_to_class_index, names = \
        load_annotation_index(args.ann)
    print(f"[subset] annotation index: {len(image_info_by_id)} images, "
          f"{len(names)} classes")

    sampled = frozen_sample(image_info_by_id.keys(), args.n, args.seed,
                            subset_root / "IMAGES_SAMPLED.txt")
    n_missing = extract_images_selectively(
        args.zip, sampled, subset_root / "images" / "train")
    write_labels(sampled, image_info_by_id, annotations_by_image_id,
                 id_to_class_index, subset_root / "labels" / "train")
    write_dataset_yaml(Path(args.yaml_out), subset_root, args.val_images, names)

    images_on_disk = len(list((subset_root / "images" / "train").glob("*.jpg")))
    labels_on_disk = len(list((subset_root / "labels" / "train").glob("*.txt")))
    print(f"[subset] DONE images_on_disk={images_on_disk} labels_on_disk={labels_on_disk}")
    if n_missing == 0 and images_on_disk == len(sampled):
        print("[subset] OK: subset complete. You may now delete train2017.zip to reclaim 18 GB.")
    else:
        print("[subset] INCOMPLETE: keep the zip; re-run this script to resume.")


if __name__ == "__main__":
    main()
