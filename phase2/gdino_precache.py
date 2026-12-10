#!/usr/bin/env python3
"""Precompute Grounding DINO teacher-2 logits for engine v18 (--vlm gdino).

Runs frozen Grounding DINO (HuggingFace transformers, default
IDEA-Research/grounding-dino-tiny) over the TRAIN split of a dataset yaml and
saves one (n_classes,) pseudo-logit vector per image into an npz cache that
_CachedGdinoTeacher serves during training.

WHY OFFLINE: GDINO (Swin-T backbone + BERT text encoder) does not fit in 6 GB
next to the student + FP32 teacher, and online inference would slow training
several times. The teacher is frozen and deterministic - its output depends
only on the image - so a cache is mathematically identical to online
inference for KD purposes.

PER-CLASS PSEUDO-LOGIT: max over GDINO boxes whose matched text label maps to
that class of  logit(score) = log(s / (1 - s));  classes with no box get
logit(--score-floor) (default 0.001 -> -6.91). The 80 COCO names are split
into chunks of --prompt-chunk classes (BERT truncates at 256 tokens - one
80-class prompt risks silently dropping the tail classes).

v2 (2026-11-01): memory/stability fix for 6 GB cards. v1 at batch 2 crawled at
0.9 img/s with continuous CUDACachingAllocator "memory mapping failed" warnings
(allocator churn + fragmentation at the VRAM ceiling). v2 changes:
  * fixed 800x800 input (pre-resized with PIL, processor do_resize=False) so
    every forward has IDENTICAL tensor shapes -> allocator reuses cached blocks;
  * fp16 autocast inference (frozen teacher; ~1e-3 score drift is irrelevant
    for pseudo-logits, documented in the ledger);
  * torch.cuda.empty_cache() every 1000 images (periodic defrag);
  * launch WITHOUT PYTORCH_CUDA_ALLOC_CONF=expandable_segments (misbehaves here).

Usage (smoke):   python gdino_precache.py --data coco_smoke.yaml --out gdino_cache_smoke.npz
Usage (subset):  python gdino_precache.py --data coco_train20k.yaml --out gdino_cache_train.npz
"""
import argparse
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image


def yaml_train_images(data_yaml):
    """Absolute image paths of the yaml's train split (mirrors ultralytics resolution)."""
    with open(data_yaml) as handle:
        cfg = yaml.safe_load(handle)
    root = Path(cfg.get("path") or "").expanduser()
    train = cfg.get("train")
    entries = list(train) if isinstance(train, (list, tuple)) else [train]
    files = []
    for entry in entries:
        candidate = Path(str(entry)).expanduser()
        if not candidate.is_absolute():
            candidate = root / candidate
        if candidate.is_dir():
            files.extend(sorted(str(p) for p in candidate.iterdir()
                                if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}))
        elif candidate.suffix.lower() == ".txt":
            with open(candidate) as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    item = Path(line).expanduser()
                    files.append(str(item if item.is_absolute() else root / item))
        else:
            raise FileNotFoundError(f"train entry not found: {candidate}")
    return [os.path.normpath(f) for f in files], cfg


def main():
    parser = argparse.ArgumentParser(description="Grounding DINO teacher-2 logit precache")
    parser.add_argument("--data", required=True, help="dataset yaml whose TRAIN split is cached")
    parser.add_argument("--out", required=True, help="output npz path")
    parser.add_argument("--model", default="IDEA-Research/grounding-dino-tiny")
    parser.add_argument("--device", default="0")
    parser.add_argument("--prompt-chunk", type=int, default=40,
                        help="classes per text prompt (80 classes -> 2 chunks)")
    parser.add_argument("--threshold", type=float, default=0.2, help="GDINO box score threshold")
    parser.add_argument("--text-threshold", type=float, default=0.2)
    parser.add_argument("--score-floor", type=float, default=0.001,
                        help="score given to classes with no GDINO box")
    parser.add_argument("--batch", type=int, default=2, help="images per forward (VRAM)")
    parser.add_argument("--limit", type=int, default=0, help="process only first N images (smoke)")
    args = parser.parse_args()

    files, cfg = yaml_train_images(args.data)
    names = cfg.get("names")
    class_names = list(names.values()) if isinstance(names, dict) else list(names)
    n_classes = len(class_names)
    if args.limit:
        files = files[:args.limit]
    print(f"[precache] {len(files)} images, {n_classes} classes, model={args.model}", flush=True)

    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(args.model)
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    print(f"[precache] model loaded on {device}", flush=True)

    chunks = [class_names[i:i + args.prompt_chunk] for i in range(0, n_classes, args.prompt_chunk)]
    prompts = [". ".join(chunk) + "." for chunk in chunks]
    chunk_of_class = [ci for ci, chunk in enumerate(chunks) for _ in chunk]
    lower_names = [str(n).lower() for n in class_names]
    floor_logit = math.log(args.score_floor / (1 - args.score_floor))

    logits = np.full((len(files), n_classes), floor_logit, dtype=np.float32)
    detected_per_class = np.zeros(n_classes, dtype=np.int64)
    unmatched = {}
    classes_per_image = []
    started = time.time()

    for start in range(0, len(files), args.batch):
        batch_files = files[start:start + args.batch]
        images = []
        for path in batch_files:
            with Image.open(path) as pil_image:
                images.append(pil_image.convert("RGB").resize((800, 800)))
        best_scores = [[args.score_floor] * n_classes for _ in batch_files]
        with torch.no_grad():
            for chunk_index, prompt in enumerate(prompts):
                inputs = processor(images=images, text=[prompt] * len(images),
                                   do_resize=False, return_tensors="pt").to(device)
                if device != "cpu":
                    with torch.autocast("cuda", dtype=torch.float16):
                        outputs = model(**inputs)
                else:
                    outputs = model(**inputs)
                results = processor.post_process_grounded_object_detection(
                    outputs, inputs["input_ids"],
                    threshold=args.threshold, text_threshold=args.text_threshold,
                    target_sizes=[img.size[::-1] for img in images])
                for image_index, result in enumerate(results):
                    labels = result.get("text_labels", result.get("labels"))
                    for label, score in zip(labels, result["scores"].tolist()):
                        key = " ".join(str(label).strip().lower().split())
                        cls = lower_names.index(key) if key in lower_names else None
                        if cls is None:
                            for candidate_index, name in enumerate(lower_names):
                                if name in key or key in name:
                                    cls = candidate_index
                                    break
                        if cls is None:
                            unmatched[key] = unmatched.get(key, 0) + 1
                            continue
                        if chunk_of_class[cls] != chunk_index:
                            continue    # class belongs to another prompt chunk
                        if score > best_scores[image_index][cls]:
                            best_scores[image_index][cls] = score
        for image_index in range(len(batch_files)):
            seen = 0
            for cls in range(n_classes):
                score = min(max(best_scores[image_index][cls], 1e-6), 1.0 - 1e-6)
                logits[start + image_index, cls] = math.log(score / (1.0 - score))
                if best_scores[image_index][cls] > args.score_floor:
                    detected_per_class[cls] += 1
                    seen += 1
            classes_per_image.append(seen)
        done = start + len(batch_files)
        if device != "cpu" and done % 1000 == 0:
            torch.cuda.empty_cache()
        if (start // args.batch) % 100 == 0:
            rate = done / max(time.time() - started, 1e-6)
            eta_min = (len(files) - done) / max(rate, 1e-6) / 60
            print(f"[precache] {done}/{len(files)} images ({rate:.1f} img/s, ETA {eta_min:.0f} min)",
                  flush=True)

    np.savez(args.out, logits=logits, paths=np.array(files))
    elapsed = time.time() - started
    print(f"[precache] DONE {args.out}: logits {logits.shape}, "
          f"classes never detected = {int((detected_per_class == 0).sum())}/{n_classes}, "
          f"mean classes/image = {float(np.mean(classes_per_image)):.1f}, "
          f"{elapsed:.0f}s ({len(files) / max(elapsed, 1e-6):.2f} img/s)", flush=True)
    if unmatched:
        top = sorted(unmatched.items(), key=lambda kv: -kv[1])[:15]
        print(f"[precache] top unmatched GDINO labels: {top}", flush=True)
    print("[precache] PRECACHE-DONE", flush=True)


if __name__ == "__main__":
    main()
