"""
ml/export_onnx.py
-----------------
Exports each frozen ImageNet backbone to ONNX so the API can serve it with
ONNX Runtime (no TensorFlow needed at inference time).

The exported graph maps  image (N,260,260,3) float32 [0,255]
                     ->  last-conv feature map (N,h,w,C)

The spatial feature map (not just the pooled vector) is exported on purpose:
it is what Grad-CAM needs. Pooling + the trained head run in NumPy
(ml/inference_core.py).

Usage:
    python -m ml.export_onnx                 # all backbones
    python -m ml.export_onnx --only resnet50
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import config

ONNX_DIR = config.ARTIFACTS_DIR / "onnx"
CHUNK_BYTES = 24 * 1024 * 1024        # keep every file < 25 MB (GitHub / transfer friendly)


def _onnx_friendly(name: str, base):
    """EfficientNetV2's built-in Normalization layer stores mean/variance as
    variables that tf2onnx turns into graph *inputs*. Rebuild it without the
    built-in preprocessing, copy the weights, and apply the identical
    normalisation with constants instead."""
    if name != "efficientnetv2b2":
        return base
    import keras
    from keras import layers

    core = keras.applications.EfficientNetV2B2(include_top=False, weights=None,
                                               input_shape=(*config.IMG_SIZE, 3), include_preprocessing=False)
    for layer in core.layers:
        if layer.weights:
            layer.set_weights(base.get_layer(layer.name).get_weights())
    mean = np.array([0.485, 0.456, 0.406], np.float32)
    std = np.array([0.229, 0.224, 0.225], np.float32)
    inp = layers.Input((*config.IMG_SIZE, 3))
    x = layers.Rescaling(scale=(1.0 / 255.0) / std, offset=-mean / std)(inp)
    return keras.Model(inp, core(x), name="backbone_efficientnetv2b2_onnx")


def export_backbone(name: str) -> Path:
    from .models import build_backbone

    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    out = ONNX_DIR / f"{name}.onnx"
    base = build_backbone(name)
    x = (np.random.default_rng(0).random((2, *config.IMG_SIZE, 3)) * 255).astype(np.float32)
    ref = base.predict(x, verbose=0)          # builds the graph (required before export)
    exportable = _onnx_friendly(name, base)
    exportable.predict(x[:1], verbose=0)
    exportable.export(str(out), format="onnx", verbose=False)

    # Parity check Keras vs ONNX Runtime
    import onnxruntime as ort

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    err = float(np.abs(ref - got).max() / (np.abs(ref).max() + 1e-8))
    print(f"[export] {name}: {out.name} {out.stat().st_size/1e6:.1f} MB  out={got.shape}  rel.err={err:.2e}")
    assert err < 1e-3, f"ONNX parity check failed for {name}"
    return out


def chunk_artifacts():
    """Split large .onnx files into <25 MB parts + write a manifest with SHA-256.

    The API transparently re-assembles and verifies them on first start
    (dashboard-api/model_store.py).
    """
    manifest = {"chunk_bytes": CHUNK_BYTES, "files": {}}
    parts_dir = ONNX_DIR / "parts"
    parts_dir.mkdir(exist_ok=True)
    for f in sorted(ONNX_DIR.glob("*.onnx")):
        data = f.read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        parts = []
        for i in range(0, len(data), CHUNK_BYTES):
            p = parts_dir / f"{f.name}.part{i // CHUNK_BYTES:02d}"
            p.write_bytes(data[i:i + CHUNK_BYTES])
            parts.append(p.name)
        manifest["files"][f.name] = {"sha256": sha, "bytes": len(data), "parts": parts}
        print(f"[chunk] {f.name}: {len(parts)} part(s)")
    (ONNX_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(config.BACKBONES))
    ap.add_argument("--no-chunk", action="store_true")
    args = ap.parse_args()
    for name in args.only:
        export_backbone(name)
    if not args.no_chunk:
        chunk_artifacts()


if __name__ == "__main__":
    main()
