"""
ml/engine.py
------------
The inference engine that powers the API *and* the offline evaluation.

    bytes ──► decode/EXIF ──► quality checks ──► resize 260×260
          ──► ONNX Runtime backbones (feature maps)
          ──► NumPy heads ──► P(abnormal) per model
          ──► OOD gate (Mahalanobis on ResNet50 features)  ──► reject if out-of-distribution
          ──► weighted probability fusion (thesis §3.7) ──► threshold 0.5 (thesis §3.8)
          ──► Grad-CAM (analytic, per model, averaged over the ensemble)

Depends only on numpy, onnxruntime, opencv-python and Pillow.
"""

from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from pathlib import Path

import numpy as np

from . import inference_core as core

# These mirror ml/config.py but are duplicated here on purpose so that the
# serving process never needs to import TensorFlow-dependent modules.
BACKBONES = {
    "resnet50": "ResNet50",
    "vgg16": "VGG16",
    "efficientnetv2b2": "EfficientNetV2B2",
    "densenet121": "DenseNet121",
}
ENSEMBLES = {
    "triple": {"display": "Triple ensemble", "members": "ResNet50 + VGG16 + EfficientNetV2B2",
               "weights": {"resnet50": 1 / 3, "vgg16": 1 / 3, "efficientnetv2b2": 1 / 3}},
    "weighted": {"display": "Weighted ensemble", "members": "0.7·ResNet50 + 0.3·VGG16",
                 "weights": {"resnet50": 0.7, "vgg16": 0.3}},
    "simple": {"display": "Simple average", "members": "0.5·ResNet50 + 0.5·VGG16",
               "weights": {"resnet50": 0.5, "vgg16": 0.5}},
}
for _k, _v in BACKBONES.items():
    ENSEMBLES[_k] = {"display": f"{_v} (single model)", "members": _v, "weights": {_k: 1.0}}

OOD_BACKBONE = "resnet50"


# ══════════════════════════════════════════════════════════════════════════════
# Artefact store: re-assembles chunked ONNX files and verifies SHA-256
# ══════════════════════════════════════════════════════════════════════════════

def ensure_onnx(onnx_dir: Path) -> dict:
    """Make sure every <name>.onnx listed in manifest.json exists and is intact."""
    manifest_path = onnx_dir / "manifest.json"
    status = {}
    if not manifest_path.exists():
        return {p.stem: "present (no manifest)" for p in onnx_dir.glob("*.onnx")}
    manifest = json.loads(manifest_path.read_text())
    for fname, meta in manifest["files"].items():
        target = onnx_dir / fname
        if target.exists() and target.stat().st_size == meta["bytes"]:
            status[Path(fname).stem] = "ok"
            continue
        parts = [onnx_dir / "parts" / p for p in meta["parts"]]
        missing = [p.name for p in parts if not p.exists()]
        if missing:
            status[Path(fname).stem] = f"missing parts: {missing}"
            continue
        data = b"".join(p.read_bytes() for p in parts)
        if hashlib.sha256(data).hexdigest() != meta["sha256"]:
            status[Path(fname).stem] = "checksum mismatch"
            continue
        target.write_bytes(data)
        status[Path(fname).stem] = "assembled"
    return status


# ══════════════════════════════════════════════════════════════════════════════
# Engine
# ══════════════════════════════════════════════════════════════════════════════

class Engine:
    def __init__(self, artifacts_dir: Path, threads: int | None = None):
        import onnxruntime as ort

        self.dir = Path(artifacts_dir)
        self.onnx_status = ensure_onnx(self.dir / "onnx")
        self.sessions, self.heads, self.load_ms = {}, {}, {}
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        # Keep resident memory low enough for a 512 MB host: don't let ONNX Runtime
        # hold on to its allocation arena between requests. Outputs are unchanged.
        so.enable_cpu_mem_arena = False
        so.enable_mem_pattern = False
        if threads:
            so.intra_op_num_threads = threads
        for name in BACKBONES:
            onnx_path = self.dir / "onnx" / f"{name}.onnx"
            head_path = self.dir / "heads" / f"{name}.npz"
            if onnx_path.exists() and head_path.exists():
                t = time.perf_counter()
                self.sessions[name] = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
                self.heads[name] = core.Head.from_npz(head_path)
                self.load_ms[name] = round((time.perf_counter() - t) * 1000)
        ood_path = self.dir / "ood.npz"
        self.ood = core.OODGate.from_npz(ood_path) if ood_path.exists() else None
        self.ort_version = ort.__version__
        self._lock = threading.Lock()

    # ── low level ──────────────────────────────────────────────────────────────
    def feature_map(self, name: str, x: np.ndarray) -> np.ndarray:
        sess = self.sessions[name]
        return sess.run(None, {sess.get_inputs()[0].name: x})[0]

    def available_strategies(self):
        return {k: v for k, v in ENSEMBLES.items() if all(m in self.sessions for m in v["weights"])}

    def ready(self) -> bool:
        return "triple" in self.available_strategies()

    # ── high level ─────────────────────────────────────────────────────────────
    def analyze(self, data: bytes, strategy: str = "triple", threshold: float = 0.5,
                explain: bool = True, enforce_ood: bool = True) -> dict:
        if strategy not in self.available_strategies():
            raise ValueError(f"Strategy '{strategy}' is not available. Options: {list(self.available_strategies())}")
        weights = ENSEMBLES[strategy]["weights"]
        timings = []

        def tick(stage, t0):
            timings.append({"stage": stage, "ms": round((time.perf_counter() - t0) * 1000, 1)})

        t = time.perf_counter()
        width, height = core.image_size(data)
        rgb = core.load_rgb(data, max_side=1024)
        rgb = core.limit_size(rgb)          # bounds memory for large photos
        tick("Decode image", t)

        t = time.perf_counter()
        quality = core.quality_checks(rgb)
        x = core.preprocess(rgb)
        tick("Quality checks + resize 260×260", t)

        # run every model of the strategy (+ ResNet50 for the OOD gate)
        needed = list(dict.fromkeys(list(weights) + ([OOD_BACKBONE] if self.ood else [])))
        per_model, fmaps = {}, {}
        with self._lock:                      # ORT sessions are thread-safe, but keep CPU usage predictable
            for name in needed:
                t = time.perf_counter()
                fmap = self.feature_map(name, x)[0]
                fmaps[name] = fmap
                pooled = fmap.mean(axis=(0, 1))[None]
                z = float(self.heads[name].logit_from_pooled(pooled)[0])
                p_norm = float(core.sigmoid(z))
                ms = round((time.perf_counter() - t) * 1000, 1)
                tick(f"{BACKBONES[name]} forward pass", t)
                per_model[name] = {
                    "display": BACKBONES[name],
                    "p_abnormal": 1.0 - p_norm,
                    "p_normal": p_norm,
                    "in_ensemble": name in weights,
                    "weight": weights.get(name, 0.0),
                    "feature_map": list(fmap.shape),
                    "latency_ms": ms,
                    "vote": "abnormal" if (1.0 - p_norm) >= threshold else "normal",
                }

        # ── OOD gate ───────────────────────────────────────────────────────────
        ood = None
        if self.ood:
            t = time.perf_counter()
            pooled = fmaps[OOD_BACKBONE].mean(axis=(0, 1))[None]
            s = float(self.ood.score(pooled)[0])
            pe = float(self.ood.p_endoscopic(pooled)[0])
            reasons = []
            if pe < 0.5:
                reasons.append("endoscopy detector: does not look like an endoscopic frame")
            if s > self.ood.threshold:
                reasons.append("novelty score above the 99.5th percentile of genuine frames")
            ood = {
                "p_endoscopic": round(pe, 4),
                "score": round(s, 3),
                "threshold": round(self.ood.threshold, 3),
                "in_distribution": not reasons,
                "reasons": reasons,
                "percentile_vs_validation": round(self.ood.percentile(s), 1),
                "method": "Endoscopy detector (logistic regression) + Mahalanobis novelty score, both on ResNet50 features",
            }
            tick("OOD gate (detector + Mahalanobis)", t)

        # ── fusion + decision ──────────────────────────────────────────────────
        t = time.perf_counter()
        fused = core.fuse({k: v["p_abnormal"] for k, v in per_model.items()}, weights)
        members = [per_model[k]["p_abnormal"] for k in weights]
        votes_abn = sum(p >= threshold for p in members)
        agreement = max(votes_abn, len(members) - votes_abn) / len(members)
        spread = float(np.std(members)) if len(members) > 1 else 0.0
        label = "abnormal" if fused >= threshold else "normal"
        confidence = fused if label == "abnormal" else 1 - fused
        tick("Probability fusion + threshold", t)

        rejected = bool(ood and not ood["in_distribution"] and enforce_ood)
        if rejected:
            verdict = "rejected"
            headline = "Not recognised as an endoscopic image"
            recommendation = ("The input is outside the distribution the models were trained on, so no "
                              "diagnosis is produced. Upload a gastroscopic / endoscopic frame.")
        elif label == "abnormal":
            verdict = "abnormal"
            headline = "Abnormal mucosa — suspected peptic ulcer"
            recommendation = ("Flag frame for gastroenterologist review. The heat-map highlights the regions "
                              "that drove the decision.")
        else:
            verdict = "normal"
            headline = "Normal mucosa"
            recommendation = "No ulcer-like pattern detected above the decision threshold."
        if not rejected and (agreement < 1.0 or abs(fused - threshold) < 0.15):
            recommendation += " Models are not unanimous / score is near the threshold — treat as uncertain."

        # ── explanation ────────────────────────────────────────────────────────
        explanation = None
        if explain and not rejected:
            t = time.perf_counter()
            explanation = self._gradcam(rgb, fmaps, weights, target=label)
            tick("Grad-CAM explanation", t)

        return {
            "verdict": verdict,
            "headline": headline,
            "label": label,
            "rejected": rejected,
            "p_abnormal": round(fused, 4),
            "confidence": round(confidence, 4),
            "threshold": threshold,
            "strategy": strategy,
            "strategy_display": ENSEMBLES[strategy]["display"],
            "strategy_members": ENSEMBLES[strategy]["members"],
            "models": per_model,
            "agreement": round(agreement, 3),
            "spread": round(spread, 4),
            "ood": ood,
            "quality": quality,
            "recommendation": recommendation,
            "explanation": explanation,
            "timings": timings,
            "total_ms": round(sum(s["ms"] for s in timings), 1),
            "image": {"width": int(width), "height": int(height)},
        }

    def _gradcam(self, rgb, fmaps, weights, target):
        import cv2

        h, w = rgb.shape[:2]
        cams = {}
        acc = np.zeros((h, w), np.float32)
        for name, wt in weights.items():
            cam = self.heads[name].gradcam(fmaps[name], target)
            cam = cv2.resize(cam, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
            cams[name] = cam
            acc += wt * cam
        acc /= sum(weights.values())
        if acc.max() > 0:
            acc /= acc.max()

        def overlay(cam):
            heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)
            heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
            out = cv2.addWeighted(rgb, 0.55, heat, 0.45, 0)   # stays uint8: far less memory
            return _b64_jpeg(out)

        return {
            "target_class": target,
            "ensemble_overlay": overlay(acc),
            "heatmap": _b64_png((acc * 255).astype(np.uint8)),
            "per_model": {BACKBONES[k]: overlay(v) for k, v in cams.items()},
            "method": "Grad-CAM on the last convolutional block, computed analytically through the head; "
                      "ensemble map = weighted mean of member maps",
        }


def _b64_jpeg(rgb: np.ndarray) -> str:
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf.tobytes()).decode()


def _b64_png(gray: np.ndarray) -> str:
    import cv2
    ok, buf = cv2.imencode(".png", gray)
    return base64.b64encode(buf.tobytes()).decode()
