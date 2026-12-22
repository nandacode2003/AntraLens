"""
ml/build_dataset.py
-------------------
Builds the binary normal / abnormal folder dataset used to train the deployed
models when the original 1,997-image thesis dataset is not available.

  abnormal : the team's Roboflow "stomach-ulcer" set (236 annotated peptic-ulcer
             frames, 224×224, YOLOv8 export). Bounding boxes are ignored – every
             frame contains an ulcer, so the image-level label is "abnormal".
  normal   : normal upper-GI landmark frames (pylorus, retroflex-stomach, z-line)
             from the public Hyper-Kvasir dataset (fetch_normal_images.py).

Two safeguards against the classic "the model learns the dataset, not the
disease" shortcut:

  1. Leakage-safe GROUP split. The ulcer frames are consecutive video frames
     (file numbers 22, 23, 24 …). Neighbouring frames are near-identical, so a
     random split would put copies of the same scene in train and test.
     Frames are grouped into clips (gap in frame number > 3 => new clip) and
     whole clips are assigned to train / valid / test (≈70/20/10, as in the thesis).

  2. Source harmonisation. Hyper-Kvasir frames have black borders and an
     on-screen overlay; the ulcer frames are tight 224×224 crops. Normal frames
     are therefore centre-cropped (central 70 %) and resized to 224×224 exactly
     like the abnormal ones, so border / resolution cues cannot separate classes.

Usage:
    python -m ml.build_dataset --ulcer-zip "stomach ulcer.v1i.yolov8.zip" --normal-zip normal_upper_gi.zip
Output: data/dataset peptic ulcer/{train,valid,test}/{abnormal,normal}/
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

from PIL import Image

from . import config

SIZE = 224
SPLIT_FRAC = {"train": 0.70, "valid": 0.20, "test": 0.10}
CLIP_GAP = 3


def frame_no(name: str) -> int:
    m = re.match(r"(\d+)", Path(name).name)
    return int(m.group(1)) if m else -1


def clips_from(names: list[str]) -> list[list[str]]:
    names = sorted(names, key=frame_no)
    clips, cur, last = [], [], None
    for n in names:
        f = frame_no(n)
        if last is not None and f - last > CLIP_GAP:
            clips.append(cur); cur = []
        cur.append(n); last = f
    if cur:
        clips.append(cur)
    return clips


def assign_groups(clips, seed=config.SEED):
    """Greedy: shuffle clips, fill test, then valid, rest -> train (by frame count)."""
    total = sum(len(c) for c in clips)
    rng = random.Random(seed)
    order = clips[:]
    rng.shuffle(order)
    out = {"train": [], "valid": [], "test": []}
    targets = {"test": SPLIT_FRAC["test"] * total, "valid": SPLIT_FRAC["valid"] * total}
    for c in order:
        for s in ("test", "valid"):
            if sum(len(x) for x in out[s]) + len(c) <= targets[s] * 1.15:
                out[s].append(c); break
        else:
            out["train"].append(c)
    return out


def harmonise(img: Image.Image, crop: float | None) -> Image.Image:
    img = img.convert("RGB")
    if crop:
        w, h = img.size
        cw, ch = int(w * crop), int(h * crop)
        img = img.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))
    return img.resize((SIZE, SIZE), Image.BILINEAR)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ulcer-zip", required=True)
    ap.add_argument("--normal-zip", required=True)
    ap.add_argument("--normal-ratio", type=float, default=1.0, help="normal images per abnormal image in each split")
    ap.add_argument("--normal-crop", type=float, default=0.70)
    ap.add_argument("--out", default=str(config.DATASET_DIR))
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)

    # ── abnormal: ulcer frames, grouped by clip ────────────────────────────────
    uz = zipfile.ZipFile(args.ulcer_zip)
    ulcer = [n for n in uz.namelist() if "/images/" in n and n.lower().endswith((".jpg", ".jpeg", ".png"))]
    clips = clips_from(ulcer)
    groups = assign_groups(clips)
    counts = {}
    for split, cl in groups.items():
        d = out / split / "abnormal"; d.mkdir(parents=True, exist_ok=True)
        n = 0
        for clip in cl:
            for name in clip:
                img = harmonise(Image.open(io.BytesIO(uz.read(name))), None)
                img.save(d / f"ulcer_{frame_no(name):05d}.jpg", quality=95); n += 1
        counts[split] = {"abnormal": n, "abnormal_clips": len(cl)}

    # ── normal: Hyper-Kvasir upper-GI landmarks ────────────────────────────────
    nz = zipfile.ZipFile(args.normal_zip)
    normals = sorted(n for n in nz.namelist() if n.lower().endswith((".jpg", ".jpeg", ".png")))
    random.Random(config.SEED).shuffle(normals)
    by_class = defaultdict(list)
    for n in normals:
        by_class[n.split("/")[0]].append(n)
    # stratify landmarks across splits (round-robin)
    pool = [x for trio in zip(*by_class.values()) for x in trio] or normals
    i = 0
    for split in ("train", "valid", "test"):
        k = int(round(counts[split]["abnormal"] * args.normal_ratio))
        d = out / split / "normal"; d.mkdir(parents=True, exist_ok=True)
        for name in pool[i:i + k]:
            img = harmonise(Image.open(io.BytesIO(nz.read(name))), args.normal_crop)
            img.save(d / f"{Path(name).stem}.jpg", quality=95)
        counts[split]["normal"] = k
        i += k

    meta = {
        "abnormal_source": "Team Roboflow project spandan-nanda/stomach-ulcer-k7mgg v1 (236 peptic-ulcer frames)",
        "normal_source": "Hyper-Kvasir (Borgli et al., Sci Data 2020) – pylorus / retroflex-stomach / z-line",
        "split": "group split by video clip for abnormal frames (no clip shared between splits)",
        "harmonisation": f"normal frames centre-cropped {args.normal_crop:.0%} and resized to {SIZE}x{SIZE}",
        "counts": counts,
    }
    (out / "DATASET_INFO.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
