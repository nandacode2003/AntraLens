"""
ml/train.py
-----------
Trains the four backbones from the research notebook (cell 10) with the common
frozen-backbone classification head, then writes the deployable artefacts.

Two equivalent modes:

  --mode full    End-to-end Keras training on images, *literally* the notebook
                 code (augmentation layers inside the model). Use on a GPU / Colab.

  --mode cached  CPU-friendly. Because the backbone is frozen and called with
                 training=False, head(backbone(aug(x))) only needs the backbone
                 output. We pre-compute pooled backbone features for one freshly
                 augmented view of every training image *per epoch* (5 views for
                 5 epochs) with ONNX Runtime, then fit the identical head with the
                 identical optimiser, LR, callbacks and checkpointing.

Both modes write:
  artifacts/heads/<backbone>.npz       head weights (BN + Dense256 + Dense1)
  artifacts/history/<backbone>.json    per-epoch loss / accuracy / val_* / lr

Usage:
  python -m ml.train --mode cached               # all four backbones
  python -m ml.train --mode full --only resnet50
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import config

HEADS_DIR = config.ARTIFACTS_DIR / "heads"
HIST_DIR = config.ARTIFACTS_DIR / "history"
FEAT_DIR = config.WORK_DIR / "features"


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════

def save_head(name: str, model) -> Path:
    """Extract the trainable head of a (full or head-only) Keras model to .npz."""
    bn = model.get_layer("head_bn")
    d1 = model.get_layer("head_dense")
    d2 = model.get_layer("head_out")
    gamma, beta, mm, mv = [w for w in bn.get_weights()]
    w1, b1 = d1.get_weights()
    w2, b2 = d2.get_weights()
    HEADS_DIR.mkdir(parents=True, exist_ok=True)
    out = HEADS_DIR / f"{name}.npz"
    np.savez(out, gamma=gamma, beta=beta, moving_mean=mm, moving_var=mv,
             w1=w1, b1=b1, w2=w2, b2=b2, eps=np.float32(bn.epsilon))
    return out


def save_history(name: str, history, extra: dict):
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    h = {k: [float(v) for v in vals] for k, vals in history.history.items()}
    h.update(extra)
    (HIST_DIR / f"{name}.json").write_text(json.dumps(h, indent=2))


def ort_session(name: str):
    import onnxruntime as ort

    path = config.ARTIFACTS_DIR / "onnx" / f"{name}.onnx"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing – run `python -m ml.export_onnx` first")
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


# ══════════════════════════════════════════════════════════════════════════════
# Cached-feature mode
# ══════════════════════════════════════════════════════════════════════════════

def _image_batches(split: str, shuffle: bool):
    """Yields (images float32 [0,255], labels) exactly like the notebook loader."""
    import tensorflow as tf

    ds = tf.keras.utils.image_dataset_from_directory(
        Path(config.DATASET_DIR) / split, image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE, label_mode="int", shuffle=shuffle,
        seed=config.SEED if shuffle else None)
    assert ds.class_names == config.CLASS_NAMES
    return ds


def extract_features(name: str, n_views: int = config.EPOCHS) -> Path:
    """Pooled backbone features: n_views augmented train views + clean train/valid/test."""
    import tensorflow as tf
    from .models import build_augmentation

    FEAT_DIR.mkdir(parents=True, exist_ok=True)
    out = FEAT_DIR / f"{name}.npz"
    if out.exists():
        print(f"[features] {name}: cached at {out}")
        return out

    sess = ort_session(name)
    inp = sess.get_inputs()[0].name
    aug = build_augmentation()
    tf.keras.utils.set_random_seed(config.SEED)

    def pooled(x):
        return sess.run(None, {inp: np.asarray(x, dtype=np.float32)})[0].mean(axis=(1, 2))

    arrays = {}
    t0 = time.time()
    # clean splits (no shuffle -> deterministic order)
    for split in config.SPLITS:
        feats, labels = [], []
        for xb, yb in _image_batches(split, shuffle=False):
            feats.append(pooled(xb.numpy()))
            labels.append(yb.numpy())
        arrays[f"{split}_x"] = np.concatenate(feats)
        arrays[f"{split}_y"] = np.concatenate(labels)
        print(f"[features] {name} {split}: {arrays[f'{split}_x'].shape}  ({time.time()-t0:.0f}s)")

    # augmented training views: one independent random augmentation per epoch
    train_ds = _image_batches("train", shuffle=False)
    for v in range(n_views):
        feats = []
        for xb, _ in train_ds:
            feats.append(pooled(aug(xb, training=True).numpy()))
        arrays[f"train_aug{v}_x"] = np.concatenate(feats)
        print(f"[features] {name} aug view {v+1}/{n_views}  ({time.time()-t0:.0f}s)")

    np.savez(out, **arrays)
    return out


def train_cached(name: str):
    import keras
    from .models import build_head_on_features, callbacks, compile_model

    d = np.load(extract_features(name))
    views = [d[f"train_aug{v}_x"] for v in range(config.EPOCHS)]
    y_train = d["train_y"].astype("float32")
    x_val, y_val = d["valid_x"], d["valid_y"].astype("float32")

    class EpochViews(keras.utils.PyDataset):
        """Epoch e sees augmented view e, reshuffled every epoch (seed 42)."""

        def __init__(self):
            super().__init__()
            self.epoch = 0
            self.rng = np.random.default_rng(config.SEED)
            self._shuffle()

        def _shuffle(self):
            self.order = self.rng.permutation(len(y_train))

        def __len__(self):
            return int(np.ceil(len(y_train) / config.BATCH_SIZE))

        def __getitem__(self, i):
            idx = self.order[i * config.BATCH_SIZE:(i + 1) * config.BATCH_SIZE]
            return views[self.epoch % len(views)][idx], y_train[idx]

        def on_epoch_end(self):
            self.epoch += 1
            self._shuffle()

    keras.utils.set_random_seed(config.SEED)
    model = compile_model(build_head_on_features(views[0].shape[1]), config.BACKBONES[name]["lr"])
    ckpt = config.WORK_DIR / f"best_head_{name}.keras"
    print(f"\nTraining {config.BACKBONES[name]['display']} head  lr={config.BACKBONES[name]['lr']}  epochs={config.EPOCHS}")
    hist = model.fit(EpochViews(), validation_data=(x_val, y_val), epochs=config.EPOCHS,
                     callbacks=callbacks(str(ckpt)), verbose=2)
    best = keras.models.load_model(ckpt)          # best val_loss checkpoint, like the notebook
    save_head(name, best)
    save_history(name, hist, {"mode": "cached", "lr": config.BACKBONES[name]["lr"]})
    print(f"[train] {name}: best val_accuracy={max(hist.history['val_accuracy']):.4f}")


# ══════════════════════════════════════════════════════════════════════════════
# Full (notebook-identical) mode – GPU / Colab
# ══════════════════════════════════════════════════════════════════════════════

def train_full(name: str):
    import keras
    from .data import tf_datasets
    from .models import build_classifier, callbacks, compile_model

    keras.utils.set_random_seed(config.SEED)
    train_ds, valid_ds, _ = tf_datasets()
    model = compile_model(build_classifier(name), config.BACKBONES[name]["lr"])
    config.WORK_DIR.mkdir(parents=True, exist_ok=True)
    ckpt = config.WORK_DIR / f"best_model_{config.BACKBONES[name]['display']}.keras"
    print(f"\nTraining Model {config.BACKBONES[name]['display']} with LR={config.BACKBONES[name]['lr']} for {config.EPOCHS} epochs...")
    hist = model.fit(train_ds, validation_data=valid_ds, epochs=config.EPOCHS, callbacks=callbacks(str(ckpt)))
    best = keras.models.load_model(ckpt)
    save_head(name, best)
    save_history(name, hist, {"mode": "full", "lr": config.BACKBONES[name]["lr"]})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cached", "full"], default="cached")
    ap.add_argument("--only", nargs="*", default=list(config.BACKBONES))
    args = ap.parse_args()
    for name in args.only:
        (train_cached if args.mode == "cached" else train_full)(name)


if __name__ == "__main__":
    main()
