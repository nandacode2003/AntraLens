"""
ml/evaluate.py
--------------
Evaluates every backbone and every ensemble strategy on the held-out TEST split
using the *serving* code path (ml/engine.py: Pillow/OpenCV pre-processing ->
ONNX Runtime -> NumPy head), and writes artifacts/metrics.json which the
dashboard's "Model Performance" page renders.

Convention (thesis §3.9): abnormal / ulcer-bearing = POSITIVE class.

Usage:
    python -m ml.evaluate
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import config
from . import inference_core as core
from .data import integrity_report, list_images, split_counts
from .engine import ENSEMBLES, Engine

# Values reported in the thesis (Tables 4.1-4.4), shown side-by-side in the UI.
THESIS_REPORTED = {
    "validation_accuracy": {"resnet50": 0.97, "vgg16": 0.96, "efficientnetv2b2": 0.9575, "densenet121": 0.8575},
    "test": {
        "resnet50": {"accuracy": 0.97, "precision": 0.9796, "recall": 0.96, "f1": 0.9697, "tp": 96, "fn": 4, "fp": 2, "tn": 98},
        "densenet121": {"accuracy": 0.84, "precision": 0.9595, "recall": 0.71, "f1": 0.8161, "tp": 71, "fn": 29, "fp": 3, "tn": 97},
        "vgg16": {"accuracy": 0.935, "precision": 0.9677, "recall": 0.90, "f1": 0.9326, "tp": 90, "fn": 10, "fp": 3, "tn": 97},
        "efficientnetv2b2": {"accuracy": 0.96, "precision": 0.9694, "recall": 0.95, "f1": 0.9596, "tp": 95, "fn": 5, "fp": 3, "tn": 97},
        "triple": {"accuracy": 0.98, "precision": 0.9898, "recall": 0.97, "f1": 0.9798, "tp": 97, "fn": 3, "fp": 1, "tn": 99},
    },
    "ensembles_accuracy": {"simple": 0.965, "weighted": 0.97, "triple": 0.98},
}


def binary_metrics(y_pos: np.ndarray, p: np.ndarray, thr: float = config.DECISION_THRESHOLD) -> dict:
    pred = p >= thr
    tp = int((pred & y_pos).sum()); fn = int((~pred & y_pos).sum())
    fp = int((pred & ~y_pos).sum()); tn = int((~pred & ~y_pos).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    eps = 1e-7
    ll = float(-np.mean(y_pos * np.log(p + eps) + (~y_pos) * np.log(1 - p + eps)))
    fpr, tpr, auc = roc(y_pos, p)
    return {"accuracy": (tp + tn) / len(p), "precision": prec, "recall": rec, "specificity": spec,
            "f1": f1, "auc": auc, "log_loss": ll, "tp": tp, "fn": fn, "fp": fp, "tn": tn,
            "roc": {"fpr": fpr, "tpr": tpr}}


def roc(y_pos, p, n_points=60):
    order = np.argsort(-p)
    y = y_pos[order]
    tps = np.cumsum(y); fps = np.cumsum(~y)
    tpr = np.r_[0, tps / max(y.sum(), 1)]
    fpr = np.r_[0, fps / max((~y).sum(), 1)]
    auc = float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))
    idx = np.unique(np.linspace(0, len(fpr) - 1, n_points).astype(int))
    return [round(float(v), 4) for v in fpr[idx]], [round(float(v), 4) for v in tpr[idx]], auc


def probabilities(engine: Engine, split: str, batch: int = 16):
    """P(abnormal) per backbone for every image of a split (serving pre-processing)."""
    items = list_images(split)
    y_pos = np.array([lbl == 0 for _, lbl in items])     # label 0 = abnormal = positive
    probs = {n: [] for n in engine.sessions}
    pooled_ood = []
    for i in range(0, len(items), batch):
        x = np.concatenate([core.preprocess(core.load_rgb(Path(p).read_bytes())) for p, _ in items[i:i + batch]])
        for n in engine.sessions:
            fmap = engine.feature_map(n, x)
            pooled = fmap.mean(axis=(1, 2))
            probs[n].append(1.0 - core.sigmoid(engine.heads[n].logit_from_pooled(pooled)))
            if n == "resnet50":
                pooled_ood.append(pooled)
    return items, y_pos, {n: np.concatenate(v) for n, v in probs.items()}, np.concatenate(pooled_ood)


def main():
    t0 = time.time()
    engine = Engine(config.ARTIFACTS_DIR)
    print(f"[eval] models loaded: {list(engine.sessions)}")

    items, y_pos, P, pooled_test = probabilities(engine, "test")
    _, yv_pos, PV, _ = probabilities(engine, "valid")

    results, val_results = {}, {}
    for key, spec in ENSEMBLES.items():
        if not all(m in P for m in spec["weights"]):
            continue
        w = spec["weights"]
        fused = sum(P[m] * wt for m, wt in w.items()) / sum(w.values())
        fused_v = sum(PV[m] * wt for m, wt in w.items()) / sum(w.values())
        results[key] = binary_metrics(y_pos, fused)
        val_results[key] = binary_metrics(yv_pos, fused_v)
        results[key]["display"] = spec["display"]
        results[key]["members"] = spec["members"]
        print(f"[eval] {key:18s} test acc={results[key]['accuracy']:.4f}  P={results[key]['precision']:.4f} "
              f"R={results[key]['recall']:.4f}  F1={results[key]['f1']:.4f}  AUC={results[key]['auc']:.4f}")

    # OOD gate acceptance of genuine (in-distribution) test images
    ood = None
    if engine.ood:
        s = engine.ood.score(pooled_test)
        rep_path = config.ARTIFACTS_DIR / "ood_report.json"
        ood = {"threshold": engine.ood.threshold, "percentile": config.OOD_PERCENTILE,
               "test_in_distribution_accept_rate": float(engine.ood.accept(pooled_test).mean()),
               "test_score_median": float(np.median(s)),
               "fit_report": json.loads(rep_path.read_text()) if rep_path.exists() else None}
        controls = sorted((config.REPO_ROOT / "dashboard-api" / "samples").glob("control_*"))
        if controls:
            x = np.concatenate([core.preprocess(core.load_rgb(c.read_bytes())) for c in controls])
            pooled_c = engine.feature_map("resnet50", x).mean(axis=(1, 2))
            acc = engine.ood.accept(pooled_c)
            cs = engine.ood.p_endoscopic(pooled_c)
            ood["controls"] = {"total": len(controls), "rejected": int((~acc).sum()),
                               "p_endoscopic": {c.name: round(float(v), 3) for c, v in zip(controls, cs)}}
            print(f"[eval] OOD controls rejected: {ood['controls']['rejected']}/{len(controls)}  {ood['controls']['p_endoscopic']}")

    histories = {}
    for n in config.BACKBONES:
        f = config.ARTIFACTS_DIR / "history" / f"{n}.json"
        if f.exists():
            histories[n] = json.loads(f.read_text())

    per_image = [{"file": Path(p).name, "label": config.CLASS_NAMES[l],
                  **{n: round(float(P[n][i]), 4) for n in P}} for i, (p, l) in enumerate(items)]

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M"),
        "positive_class": config.POSITIVE_CLASS,
        "threshold": config.DECISION_THRESHOLD,
        "dataset": {"counts": split_counts(), "integrity": integrity_report()},
        "test": results,
        "valid": {k: {m: v[m] for m in ("accuracy", "precision", "recall", "f1", "auc")} for k, v in val_results.items()},
        "history": histories,
        "ood": ood,
        "thesis_reported": THESIS_REPORTED,
        "config": {"img_size": list(config.IMG_SIZE), "batch_size": config.BATCH_SIZE, "seed": config.SEED,
                   "epochs": config.EPOCHS, "head": config.HEAD,
                   "learning_rates": {k: v["lr"] for k, v in config.BACKBONES.items()},
                   "augmentation": config.AUGMENTATION},
    }
    (config.ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(out, indent=1))
    (config.ARTIFACTS_DIR / "test_predictions.json").write_text(json.dumps(per_image))
    print(f"[eval] wrote artifacts/metrics.json in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
