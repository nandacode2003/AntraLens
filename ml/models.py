"""
ml/models.py
------------
Model definitions, reproduced 1:1 from the research notebook (cell 9 / cell 10):

    Input(260x260x3)
      -> augmentation (RandomFlip, RandomRotation 0.05, RandomZoom 0.10, RandomContrast 0.10)
      -> ImageNet-pretrained backbone (frozen, called with training=False)
      -> GlobalAveragePooling2D
      -> BatchNormalization
      -> Dropout(0.30)
      -> Dense(256, relu)
      -> Dropout(0.25)
      -> Dense(1, sigmoid)            # = P(normal), see config.CLASS_NAMES

Note on preprocessing: exactly like the notebook, raw 0-255 RGB pixels are fed to
every backbone (no model-specific `preprocess_input`). EfficientNetV2 normalises
internally; ResNet50 / VGG16 / DenseNet121 learn the head on top of un-normalised
features. We keep this behaviour so the deployed models match the reported ones.
"""

from __future__ import annotations

import os
from pathlib import Path

import keras
from keras import layers

from . import config


def build_augmentation() -> keras.Sequential:
    a = config.AUGMENTATION
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(a["rotation_factor"]),
            layers.RandomZoom(a["zoom_factor"]),
            layers.RandomContrast(a["contrast_factor"]),
        ],
        name="augmentation",
    )


def build_backbone(name: str, input_shape=(*config.IMG_SIZE, 3)) -> keras.Model:
    """Return the frozen ImageNet backbone (include_top=False).

    By default Keras downloads the official ImageNet weights. For offline /
    air-gapped machines set PUD_BACKBONE_WEIGHTS_DIR to a folder containing
    `<name>_notop.weights.h5` files (see ml/export_onnx.py).
    """
    ctor = getattr(keras.applications, config.BACKBONES[name]["ctor"])
    local_dir = os.environ.get("PUD_BACKBONE_WEIGHTS_DIR")
    if local_dir and (Path(local_dir) / f"{name}_notop.weights.h5").exists():
        base = ctor(include_top=False, weights=None, input_shape=input_shape)
        base.load_weights(str(Path(local_dir) / f"{name}_notop.weights.h5"))
    else:
        base = ctor(include_top=False, weights="imagenet", input_shape=input_shape)
    base.trainable = False
    base._name = f"backbone_{name}"
    return base


def head_layers():
    h = config.HEAD
    return [
        layers.GlobalAveragePooling2D(name="gap"),
        layers.BatchNormalization(name="head_bn"),
        layers.Dropout(h["dropout_1"], name="head_dropout_1"),
        layers.Dense(h["dense_units"], activation="relu", name="head_dense"),
        layers.Dropout(h["dropout_2"], name="head_dropout_2"),
        layers.Dense(1, activation="sigmoid", name="head_out"),
    ]


def build_classifier(name: str) -> keras.Model:
    """Full end-to-end model exactly as trained in the notebook (GPU path)."""
    inputs = layers.Input(shape=(*config.IMG_SIZE, 3), name="image")
    x = build_augmentation()(inputs)
    base = build_backbone(name)
    x = base(x, training=False)
    for layer in head_layers():
        x = layer(x)
    return keras.Model(inputs, x, name=f"Model_{config.BACKBONES[name]['display']}")


def build_head_on_features(feature_dim: int) -> keras.Model:
    """The same trainable head, applied to cached backbone feature maps.

    Because the backbone is frozen and runs in inference mode (training=False),
    `head(backbone(aug(x)))` is identical to training this head on cached
    `backbone(aug(x))` tensors. We cache the *pooled* features (GAP is the
    head's first, parameter-free op), which is what makes CPU training feasible.
    """
    inputs = layers.Input(shape=(feature_dim,), name="pooled_features")
    x = inputs
    for layer in head_layers()[1:]:          # skip GAP – features are already pooled
        x = layer(x)
    return keras.Model(inputs, x, name="head")


def compile_model(model: keras.Model, lr: float) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def callbacks(checkpoint_path: str):
    from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

    r = config.REDUCE_LR
    return [
        EarlyStopping(monitor="val_loss", patience=config.EARLY_STOPPING_PATIENCE, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=r["factor"], patience=r["patience"], min_lr=r["min_lr"], verbose=1),
        ModelCheckpoint(checkpoint_path, monitor="val_loss", save_best_only=True, verbose=1),
    ]
