"""
ml/data.py
----------
Dataset utilities reproduced from the notebook:

  * split / class counts                     (notebook cell 1)
  * MD5 content-hash leakage check           (notebook cell 6, thesis §3.2)
  * tf.data loaders                          (notebook cell 4)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config


def list_images(split: str, root: Path = None) -> list[tuple[Path, int]]:
    """[(path, label)] with label 0 = abnormal, 1 = normal (alphabetical, like Keras)."""
    root = Path(root or config.DATASET_DIR)
    out = []
    for label, cls in enumerate(config.CLASS_NAMES):
        d = root / split / cls
        if not d.is_dir():
            raise FileNotFoundError(f"Missing folder: {d}")
        out += [(p, label) for p in sorted(d.iterdir()) if p.suffix.lower() in config.IMAGE_EXTS]
    return out


def split_counts(root: Path = None) -> dict:
    counts = {}
    for split in config.SPLITS:
        items = list_images(split, root)
        c = {cls: sum(1 for _, y in items if y == i) for i, cls in enumerate(config.CLASS_NAMES)}
        c["total"] = len(items)
        counts[split] = c
    return counts


def md5(path: Path) -> str:
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def integrity_report(root: Path = None) -> dict:
    """Exact-duplicate check across splits (thesis §3.2)."""
    hashes = {s: {md5(p) for p, _ in list_images(s, root)} for s in config.SPLITS}
    return {
        "unique_per_split": {s: len(h) for s, h in hashes.items()},
        "train_valid_overlap": len(hashes["train"] & hashes["valid"]),
        "train_test_overlap": len(hashes["train"] & hashes["test"]),
        "valid_test_overlap": len(hashes["valid"] & hashes["test"]),
        "method": "MD5 content hash of every file; overlap = identical files present in two splits",
    }


def tf_datasets():
    """The three tf.data pipelines exactly as in notebook cell 4."""
    import tensorflow as tf

    root = Path(config.DATASET_DIR)
    kw = dict(image_size=config.IMG_SIZE, batch_size=config.BATCH_SIZE, label_mode="int")
    train = tf.keras.utils.image_dataset_from_directory(root / "train", shuffle=True, seed=config.SEED, **kw)
    valid = tf.keras.utils.image_dataset_from_directory(root / "valid", shuffle=False, **kw)
    test = tf.keras.utils.image_dataset_from_directory(root / "test", shuffle=False, **kw)
    assert train.class_names == config.CLASS_NAMES, train.class_names
    at = tf.data.AUTOTUNE
    return train.prefetch(at), valid.prefetch(at), test.prefetch(at)


if __name__ == "__main__":
    print(json.dumps({"counts": split_counts(), "integrity": integrity_report()}, indent=2))
