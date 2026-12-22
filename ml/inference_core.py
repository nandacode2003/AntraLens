"""
ml/inference_core.py
--------------------
Framework-free (NumPy + ONNX Runtime) inference maths shared by:

  * ml/evaluate.py      – so the reported test metrics are computed with the
                          *exact* code path that serves predictions, and
  * dashboard-api/      – the FastAPI service.

Nothing in this file imports TensorFlow. That keeps the API light (onnxruntime
+ numpy + opencv) and makes "what we evaluated" == "what we deploy".
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np

IMG_SIZE = (260, 260)
BN_EPSILON = 1e-3          # keras.layers.BatchNormalization default


# ══════════════════════════════════════════════════════════════════════════════
# Pre-processing  (mirrors tf.keras.utils.image_dataset_from_directory)
# ══════════════════════════════════════════════════════════════════════════════

def load_rgb(data: bytes, max_side: int | None = None) -> np.ndarray:
    """Decode any common image format to an RGB uint8 array (EXIF-rotation aware)."""
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(data))
    if max_side and max(img.size) > max_side:
        img.draft("RGB", tuple(s * max_side // max(img.size) for s in img.size))  # JPEG: decode smaller
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, (0, 0, 0, 255))
        img = Image.alpha_composite(bg, img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def limit_size(rgb: np.ndarray, max_side: int = 1024) -> np.ndarray:
    """Shrink very large uploads; images up to `max_side` pass through untouched."""
    import cv2

    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb
    s = max_side / max(h, w)
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def image_size(data: bytes) -> tuple[int, int]:
    """(width, height) from the header, after EXIF rotation, without decoding pixels."""
    from PIL import Image

    img = Image.open(io.BytesIO(data))
    w, h = img.size
    return (h, w) if img.getexif().get(274) in (5, 6, 7, 8) else (w, h)


def preprocess(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 -> float32 1x260x260x3 in [0, 255].

    Bilinear resize without antialiasing and *no* normalisation – exactly what
    `image_dataset_from_directory(image_size=(260, 260))` feeds the models in
    the training notebook.
    """
    import cv2

    x = cv2.resize(rgb, (IMG_SIZE[1], IMG_SIZE[0]), interpolation=cv2.INTER_LINEAR)
    return x.astype(np.float32)[None, ...]


# ══════════════════════════════════════════════════════════════════════════════
# Classification head (GAP -> BN -> Dense256 ReLU -> Dense1 sigmoid) in NumPy
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Head:
    gamma: np.ndarray
    beta: np.ndarray
    moving_mean: np.ndarray
    moving_var: np.ndarray
    w1: np.ndarray        # (C, 256)
    b1: np.ndarray        # (256,)
    w2: np.ndarray        # (256, 1)
    b2: np.ndarray        # (1,)
    eps: float = BN_EPSILON

    @classmethod
    def from_npz(cls, path) -> "Head":
        d = np.load(path)
        return cls(**{k: d[k] for k in ("gamma", "beta", "moving_mean", "moving_var", "w1", "b1", "w2", "b2")},
                   eps=float(d["eps"]) if "eps" in d else BN_EPSILON)

    # BN in inference mode is an affine map: u = v * scale + shift
    @property
    def bn_scale(self):
        return self.gamma / np.sqrt(self.moving_var + self.eps)

    @property
    def bn_shift(self):
        return self.beta - self.moving_mean * self.bn_scale

    def logit_from_pooled(self, v: np.ndarray) -> np.ndarray:
        """v: (N, C) pooled features -> (N,) logit of P(normal)."""
        u = v * self.bn_scale + self.bn_shift
        h = np.maximum(u @ self.w1 + self.b1, 0.0)
        return (h @ self.w2 + self.b2)[:, 0]

    def gradcam(self, fmap: np.ndarray, target: str) -> np.ndarray:
        """Exact Grad-CAM for this head, computed analytically.

        fmap: (H, W, C) last-conv feature map of ONE image.
        target: "abnormal" or "normal" – the class whose evidence we visualise.

        For the logit z of P(normal):
            dz/dv = bn_scale * (W1 @ (w2 * 1[h > 0]))      (v = GAP(fmap))
            dz/dA_ij = dz/dv / (H*W)
        Grad-CAM channel weights alpha_c = mean_ij dz/dA_ij.
        The abnormal-class logit is -z (sigmoid(-z) = 1 - sigmoid(z)).
        """
        hgt, wid, _ = fmap.shape
        v = fmap.mean(axis=(0, 1))
        u = v * self.bn_scale + self.bn_shift
        active = (u @ self.w1 + self.b1) > 0
        dz_dv = self.bn_scale * (self.w1 @ (self.w2[:, 0] * active))
        alpha = dz_dv / (hgt * wid)
        if target == "abnormal":
            alpha = -alpha
        cam = np.maximum((fmap * alpha).sum(axis=-1), 0.0)
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.astype(np.float32)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fuse(prob_abnormal: dict, weights: dict) -> float:
    """Weighted probability fusion (thesis §3.7). Weights are re-normalised."""
    total = sum(weights.values())
    return float(sum(prob_abnormal[k] * w for k, w in weights.items()) / total)


# ══════════════════════════════════════════════════════════════════════════════
# Out-of-distribution gate: Mahalanobis distance in a PCA-whitened feature space
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class OODGate:
    mean: np.ndarray            # (D,) global feature mean
    components: np.ndarray      # (D, k) PCA basis
    explained_var: np.ndarray   # (k,) PCA eigenvalues
    class_means: np.ndarray     # (n_classes, k) class means in PCA space (whitened)
    threshold: float
    residual_mean: float
    residual_std: float
    calib_scores: np.ndarray    # validation (in-distribution) scores – for percentiles
    lr_w: np.ndarray | None = None   # endoscopy-detector logistic regression (on L2-normalised features)
    lr_b: float = 0.0

    @classmethod
    def from_npz(cls, path) -> "OODGate":
        d = np.load(path)
        return cls(mean=d["mean"], components=d["components"], explained_var=d["explained_var"],
                   class_means=d["class_means"], threshold=float(d["threshold"]),
                   residual_mean=float(d["residual_mean"]), residual_std=float(d["residual_std"]),
                   calib_scores=d["calib_scores"],
                   lr_w=d["lr_w"] if "lr_w" in d else None, lr_b=float(d["lr_b"]) if "lr_b" in d else 0.0)

    def p_endoscopic(self, pooled: np.ndarray) -> np.ndarray:
        """P(input is an endoscopic frame) from the supervised endoscopy detector."""
        if self.lr_w is None:
            return np.ones(len(pooled))
        x = pooled / (np.linalg.norm(pooled, axis=1, keepdims=True) + 1e-8)
        return 1.0 / (1.0 + np.exp(-(x @ self.lr_w + self.lr_b)))

    def accept(self, pooled: np.ndarray) -> np.ndarray:
        return (self.p_endoscopic(pooled) >= 0.5) & (self.score(pooled) <= self.threshold)

    def score(self, pooled: np.ndarray) -> np.ndarray:
        """pooled: (N, D) -> (N,) OOD score (higher = less like training data).

        score = min_c Mahalanobis(z, mu_c)   [in-subspace distance, whitened]
              + standardised reconstruction residual  [out-of-subspace energy]
        """
        x = pooled - self.mean
        z = x @ self.components                     # (N, k)
        zw = z / np.sqrt(self.explained_var)
        d = np.sqrt(((zw[:, None, :] - self.class_means[None]) ** 2).sum(-1)).min(axis=1)
        recon = z @ self.components.T
        resid = np.linalg.norm(x - recon, axis=1) / (np.linalg.norm(x, axis=1) + 1e-8)
        resid_z = (resid - self.residual_mean) / (self.residual_std + 1e-8)
        return d / np.sqrt(self.components.shape[1]) + np.maximum(resid_z, 0.0)

    def percentile(self, s: float) -> float:
        """Where this score falls among in-distribution validation images (0-100)."""
        return float((self.calib_scores < s).mean() * 100.0)


# ══════════════════════════════════════════════════════════════════════════════
# Lightweight image-quality checks (warnings only, never block a prediction)
# ══════════════════════════════════════════════════════════════════════════════

def quality_checks(rgb: np.ndarray) -> list[dict]:
    import cv2

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    checks = [
        {"name": "Resolution", "value": f"{w}×{h}", "ok": min(h, w) >= 128,
         "detail": "Very small images lose mucosal texture." if min(h, w) < 128 else "Adequate"},
        {"name": "Brightness", "value": round(brightness, 1), "ok": 25 <= brightness <= 235,
         "detail": "Under/over-exposed frame." if not 25 <= brightness <= 235 else "Within range"},
        {"name": "Sharpness (Laplacian var.)", "value": round(sharpness, 1), "ok": sharpness >= 15,
         "detail": "Frame looks blurred (motion / out of focus)." if sharpness < 15 else "Adequate"},
    ]
    return checks
