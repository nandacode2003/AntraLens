"""
ml/fit_ood.py
-------------
Fits the out-of-distribution (OOD) gate that stops the API from diagnosing
images that are not endoscopic frames (the "upload a photo of ice-cream"
problem). It has two complementary parts, both on pooled ResNet50 features:

1. Endoscopy detector (supervised)
   L2-normalised features -> logistic regression.
   positives : training-split endoscopic frames (both classes)
   negatives : diverse natural images (one sample image per ImageNet class,
               github.com/EliSchwartz/imagenet-sample-images), plus grey-scale
               copies. FOOD classes are held out completely so we can report
               how the gate behaves on unseen food photos.

2. Novelty score (unsupervised, Lee et al., NeurIPS 2018)
   Mahalanobis distance to the class means under a tied within-class
   covariance (PCA-k, whitened) + residual energy outside the subspace.
   Threshold = 99.5th percentile of VALIDATION (in-distribution) scores.

An image is accepted only if P(endoscopic) >= 0.5 AND novelty <= threshold.
Output: artifacts/ood.npz (+ a JSON report printed / used by evaluate.py)
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from . import config
from .train import FEAT_DIR

NEGATIVES_DIR = Path(os.environ.get("PUD_OOD_NEGATIVES", config.REPO_ROOT / "data" / "ood_negatives"))
HELD_OUT_KEYWORDS = ("ice_cream", "ice_lolly", "strawberry", "pizza", "burrito", "meat_loaf",
                     "pomegranate", "plate", "hotdog", "cheeseburger", "bagel", "pretzel", "guacamole",
                     "carbonara", "consomme", "trifle", "chocolate_sauce", "dough", "potpie", "espresso")


def fit_mahalanobis(train_x: np.ndarray, train_y: np.ndarray, calib_x: np.ndarray, k: int):
    mean = train_x.mean(0)
    xc = train_x - mean
    class_means_raw = np.stack([xc[train_y == c].mean(0) for c in range(len(config.CLASS_NAMES))])
    within = xc - class_means_raw[train_y]
    _, s, vt = np.linalg.svd(within, full_matrices=False)
    comps = vt[:k].T
    eig = (s[:k] ** 2) / (len(within) - 1) + 1e-6
    class_means = (class_means_raw @ comps) / np.sqrt(eig)
    z = xc @ comps
    resid = np.linalg.norm(xc - z @ comps.T, axis=1) / (np.linalg.norm(xc, axis=1) + 1e-8)

    from .inference_core import OODGate

    gate = OODGate(mean=mean, components=comps, explained_var=eig, class_means=class_means,
                   threshold=0.0, residual_mean=float(resid.mean()), residual_std=float(resid.std()),
                   calib_scores=np.zeros(1))
    calib = gate.score(calib_x)
    gate.threshold = float(np.percentile(calib, config.OOD_PERCENTILE))
    gate.calib_scores = np.sort(calib).astype(np.float32)
    return gate


def negative_features():
    """Pooled ResNet50 features of the negative image set (cached)."""
    cache = FEAT_DIR / "ood_negatives_resnet50.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return d["x"], list(d["names"])
    from .engine import Engine
    from . import inference_core as core

    files = sorted(p for p in NEGATIVES_DIR.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise FileNotFoundError(f"No negative images in {NEGATIVES_DIR} – clone github.com/EliSchwartz/imagenet-sample-images there")
    eng = Engine(config.ARTIFACTS_DIR)
    feats, names = [], []
    rng = np.random.default_rng(config.SEED)
    for i, f in enumerate(files):
        rgb = core.load_rgb(f.read_bytes())
        views = [rgb]
        if rng.random() < 0.3:                                    # grey-scale copy
            g = rgb.mean(-1, keepdims=True).astype(np.uint8)
            views.append(np.repeat(g, 3, -1))
        for j, v in enumerate(views):
            feats.append(eng.feature_map("resnet50", core.preprocess(v))[0].mean(axis=(0, 1)))
            names.append(f.stem + ("_gray" if j else ""))
        if i % 200 == 0:
            print(f"[ood] negatives {i}/{len(files)}")
    x = np.stack(feats)
    np.savez(cache, x=x, names=np.array(names))
    return x, names


def l2n(x):
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)


def main():
    from sklearn.linear_model import LogisticRegression

    d = np.load(FEAT_DIR / f"{config.OOD_FEATURE_BACKBONE}.npz")
    gate = fit_mahalanobis(d["train_x"], d["train_y"], d["valid_x"], config.OOD_PCA_DIM)

    neg_x, neg_names = negative_features()
    held = np.array([any(k in n for k in HELD_OUT_KEYWORDS) for n in neg_names])
    rng = np.random.default_rng(config.SEED)
    test_mask = held | (rng.random(len(neg_names)) < 0.2)          # 20 % random + all food held out
    xn_tr, xn_te = neg_x[~test_mask], neg_x[test_mask]

    pos_tr = d["train_x"]
    X = np.concatenate([l2n(pos_tr), l2n(xn_tr)])
    y = np.r_[np.ones(len(pos_tr)), np.zeros(len(xn_tr))]
    clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(X, y)
    w, b = clf.coef_[0].astype(np.float32), float(clf.intercept_[0])

    def p_endo(x):
        return 1 / (1 + np.exp(-(l2n(x) @ w + b)))

    report = {
        "endoscopic_accepted_valid": float((p_endo(d["valid_x"]) >= 0.5).mean()),
        "endoscopic_accepted_test": float((p_endo(d["test_x"]) >= 0.5).mean()),
        "negatives_rejected_heldout": float((p_endo(xn_te) < 0.5).mean()),
        "negatives_heldout_count": int(len(xn_te)),
        "food_photos_rejected": f"{int((p_endo(neg_x[held]) < 0.5).sum())}/{int(held.sum())}",
        "mahalanobis_threshold": gate.threshold,
    }
    print("[ood]", json.dumps(report))

    path = config.ARTIFACTS_DIR / "ood.npz"
    np.savez(path, mean=gate.mean.astype(np.float32), components=gate.components.astype(np.float32),
             explained_var=gate.explained_var.astype(np.float32), class_means=gate.class_means.astype(np.float32),
             threshold=np.float32(gate.threshold), residual_mean=np.float32(gate.residual_mean),
             residual_std=np.float32(gate.residual_std), calib_scores=gate.calib_scores,
             lr_w=w, lr_b=np.float32(b))
    (config.ARTIFACTS_DIR / "ood_report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
