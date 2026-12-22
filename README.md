# AntraLens — Peptic Ulcer Detection from Endoscopic Images

**Live app:** https://antralens.vercel.app · **API:** https://antralens-api.onrender.com ([health](https://antralens-api.onrender.com/health))

**Deep-learning ensemble (ResNet50 + VGG16 + EfficientNetV2B2) that classifies gastroscopy frames as _normal_ or _abnormal_ (peptic-ulcer-bearing mucosa), served as an explainable, safety-gated web application.**

B.Tech CSE Major Project · C. V. Raman Global University, Bhubaneswar · Guide: Dr. Sukant Kishoro Bisoy
Team: Sreyan Jethy · Animesh Padhy · Soham Ghosh Choudhury · Spandan Kumar Nanda

> Research prototype — not a medical device and not for clinical use.

---

## 1. What it does

Upload any image → the system

1. checks image quality (resolution, exposure, blur),
2. runs three frozen ImageNet CNN backbones (ONNX Runtime) + their trained classification heads,
3. **rejects inputs that are not endoscopic images** (out-of-distribution gate) instead of force-classifying them,
4. fuses the three probabilities (triple-average ensemble, as in the thesis) and applies the 0.5 decision threshold,
5. explains the decision with **Grad-CAM** heat-maps per model and for the ensemble,
6. reports per-model probabilities, model agreement and per-stage latency.

Every number in the UI comes from the live model — nothing is hard-coded.

## 2. Architecture

```
                 ┌───────────────────────────── React dashboard (Vite, Tailwind, Recharts) ─┐
 image upload ─► │  /predict                                                                 │
                 └──────────────┬────────────────────────────────────────────────────────────┘
                                ▼
 FastAPI ──► decode + quality checks ──► resize 260×260 (raw 0–255, same as training)
                                │
          ┌─────────────────────┼──────────────────────┐
          ▼                     ▼                      ▼
   ResNet50 (ONNX)        VGG16 (ONNX)        EfficientNetV2B2 (ONNX)        frozen ImageNet backbones
   9×9×2048               8×8×512             9×9×1408                       (last conv feature maps)
          │                     │                      │
   head → P₁              head → P₂            head → P₃                     GAP→BN→Drop.3→Dense256→Drop.25→σ
          │                     │                      │
          ├──► OOD gate (Mahalanobis on ResNet50 embedding) ──► reject non-endoscopic input
          └──────────► fusion (P₁+P₂+P₃)/3 ──► P(abnormal) ≥ 0.5 ? abnormal : normal
                                └──► Grad-CAM (analytic, per member, ensemble-weighted overlay)
```

Design decisions

| Decision | Why |
|---|---|
| Train in TensorFlow/Keras, **serve with ONNX Runtime** | API needs no TensorFlow (≈ 40 MB of deps instead of ≈ 600 MB), faster CPU inference; Keras↔ONNX parity is asserted at export (max rel. error ~1e-6). |
| Heads evaluated in **NumPy** | The head is tiny (≈ 0.4–0.6 M params); keeping it in NumPy makes Grad-CAM exact and analytic (verified against TF `GradientTape`, max diff 3e-7). |
| **Evaluation uses the serving code path** (`ml/engine.py`) | The metrics on the dashboard are the metrics of exactly what is deployed. |
| **Out-of-distribution gate** | A binary classifier always answers “normal” or “abnormal”, even for a photo of food. Two checks on the ResNet50 embedding — a logistic-regression *endoscopy detector* (endoscopic frames vs. 1,000 diverse natural images, food classes held out for testing) and a *Mahalanobis novelty score* — must both pass, otherwise no diagnosis is produced. |
| Chunked + SHA-256-verified model files | Every artefact is < 25 MB (Git / GitHub friendly); the API re-assembles and integrity-checks them on start-up. |

## 3. Research basis (thesis)

The method is the one documented in the thesis and the research notebook (`ml/notebooks/pepticulcer_btech.ipynb`):

* 260×260 input, batch 32, seed 42; train-only augmentation — horizontal flip, rotation 5 %, zoom 10 %, contrast 10 %
* four ImageNet backbones, **frozen**: VGG16, ResNet50, DenseNet121, EfficientNetV2B2
* common head: GAP → BatchNorm → Dropout 0.30 → Dense 256 ReLU → Dropout 0.25 → Dense 1 sigmoid
* Adam (LR 1e-3 ResNet50/VGG16, 5e-4 DenseNet121, 2e-4 EfficientNetV2B2), binary cross-entropy, 5 epochs, EarlyStopping + ReduceLROnPlateau + best-val-loss checkpoint
* fusion strategies: simple average (ResNet50+VGG16), weighted 0.7/0.3, **triple average** (ResNet50+VGG16+EfficientNetV2B2)
* metrics with **abnormal = positive class**

Results reported in the thesis (1,997-image dataset, 200-image test split):

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| ResNet50 | 97.00 % | 97.96 % | 96.00 % | 96.97 % |
| DenseNet121 | 84.00 % | 95.95 % | 71.00 % | 81.61 % |
| VGG16 | 93.50 % | 96.77 % | 90.00 % | 93.26 % |
| EfficientNetV2B2 | 96.00 % | 96.94 % | 95.00 % | 95.96 % |
| **Triple ensemble** | **98.00 %** | **98.98 %** | **97.00 %** | **97.98 %** |

## 4. Deployed models — data and results

The original 1,997-image dataset lives on the team’s Google Drive. The models shipped in `artifacts/` were re-trained with the **identical recipe** on a dataset assembled from:

* **abnormal** — the team’s annotated Roboflow set of **236 peptic-ulcer frames** (`spandan-nanda/stomach-ulcer-k7mgg`, bounding boxes ignored → image-level label),
* **normal** — normal upper-GI landmark frames (pylorus, retroflex-stomach, z-line) from the public **Hyper-Kvasir** dataset (Borgli et al., *Scientific Data*, 2020).

Safeguards in `ml/build_dataset.py`:

* **Leakage-safe group split** — ulcer images are consecutive video frames, so whole clips (not single frames) are assigned to train / valid / test (≈ 70 / 20 / 10). A random split would leak near-identical frames into the test set.
* **Source harmonisation** — normal frames are centre-cropped (removes Hyper-Kvasir’s black border / overlay) and resized to 224×224 like the ulcer frames, so the classifier cannot separate classes by border or resolution.
* **MD5 duplicate check** across splits (thesis §3.2).

Dataset: train 465 (155 abnormal / 310 normal) · valid 162 · test 81 (27 / 54). MD5 overlap between splits: 0.

Test-split results of the shipped models (computed by `ml/evaluate.py` through the serving code path):

| Model / strategy | Accuracy | Precision | Recall | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| **Triple ensemble** | **98.77 %** | 96.43 % | 100.00 % | 98.15 % | 98.18 % | 1.0000 |
| Weighted ensemble | 97.53 % | 93.10 % | 100.00 % | 96.30 % | 96.43 % | 0.9973 |
| Simple average | 96.30 % | 90.00 % | 100.00 % | 94.44 % | 94.74 % | 0.9952 |
| ResNet50 (single model) | 96.30 % | 92.86 % | 96.30 % | 96.30 % | 94.55 % | 0.9986 |
| EfficientNetV2B2 (single model) | 100.00 % | 100.00 % | 100.00 % | 100.00 % | 100.00 % | 1.0000 |
| VGG16 (single model) | 91.36 % | 85.71 % | 88.89 % | 92.59 % | 87.27 % | 0.9808 |
| DenseNet121 (single model) | 91.36 % | 79.41 % | 100.00 % | 87.04 % | 88.52 % | 0.9883 |

Out-of-distribution gate: genuine test frames accepted **100.0 %** · unseen natural images rejected **100.0 %** (n=301) · unseen food photos rejected **29/29** · bundled non-endoscopic controls rejected **4/4**.

Additional robustness check (not part of training): 200 *unused* Hyper-Kvasir normal frames fed raw (uncropped, with borders) — 189 accepted by the gate, 181 classified normal.

> With only 27 abnormal test frames from a handful of video clips, these numbers have wide confidence intervals; they show the pipeline works end-to-end, not clinical accuracy.

Full metrics, ROC curves, confusion matrices and training curves: dashboard → *Model Performance*, or `artifacts/metrics.json`.

To reproduce the thesis numbers exactly, point the pipeline at the original data (see §6).

## 5. Quick start (Windows)

Prerequisites: Python 3.10–3.13, Node.js 18+.

```bat
setup.bat          :: one-time: creates .venv, installs API + dashboard deps
start.bat          :: starts API on :8000 and dashboard on :5173, opens the browser
```

Manual equivalent:

```bash
# API
cd dashboard-api
pip install -r requirements.txt
uvicorn main:app --port 8000          # first start re-assembles the ONNX models (~2 s)

# Dashboard (new terminal)
cd dashboard
npm install
npm run dev                           # http://localhost:5173
```

Tests (real models, no mocks):

```bash
cd dashboard-api
pytest -q test_integration.py
```

### API

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | status, loaded models, artefact integrity |
| GET | `/model-info` | backbones, head, training config, strategies |
| GET | `/metrics` | evaluation results (`artifacts/metrics.json`) |
| GET | `/samples`, `/samples/{file}` | bundled demo images with ground truth |
| GET | `/pipeline-stages` | inference pipeline description |
| POST | `/predict` | `file`, `strategy` (triple · weighted · simple · resnet50 · vgg16 · efficientnetv2b2 · densenet121), `threshold`, `explain`, `enforce_ood` |

Interactive docs: http://localhost:8000/docs

## 6. Re-training

```bash
pip install -r ml/requirements.txt

# (a) build the dataset used by the shipped models
python fetch_normal_images.py               # -> normal_upper_gi.zip (Hyper-Kvasir via Roboflow Universe)
python -m ml.build_dataset --ulcer-zip "stomach ulcer.v1i.yolov8.zip" --normal-zip normal_upper_gi.zip --normal-ratio 2

# (b) or use the original thesis dataset: folder with train/valid/test/{abnormal,normal}
#     e.g. on Colab: --dataset "/content/drive/MyDrive/dataset peptic ulcer"

python -m ml.run_pipeline                    # CPU: cached-feature training (mathematically equivalent, frozen backbones)
python -m ml.run_pipeline --mode full        # GPU: literally the notebook's end-to-end Keras training
```

Negatives for the OOD gate: `git clone https://github.com/EliSchwartz/imagenet-sample-images data/ood_negatives`

`run_pipeline` = dataset checks → ONNX export → train 4 heads → fit OOD gate → evaluate (serving path) → package artefacts.

**Why the CPU mode is exact:** the backbone is frozen and called with `training=False`, so `head(backbone(augment(x)))` only depends on the backbone output. The pipeline caches pooled backbone features of one freshly augmented view per training image *per epoch* (5 views for 5 epochs) and trains the identical head with the identical optimiser, learning rate, callbacks and checkpointing.

## 7. Repository layout

```
ml/                     training & evaluation (built from the research notebook)
  notebooks/            original Colab notebook
  config.py             every hyper-parameter (thesis Tables 3.2–3.3)
  data.py               loaders, split counts, MD5 leakage check
  models.py             backbone + common head (Keras)
  build_dataset.py      leakage-safe dataset assembly
  train.py              full (GPU) / cached-feature (CPU) training
  export_onnx.py        Keras → ONNX + parity check + chunking
  fit_ood.py            Mahalanobis out-of-distribution gate
  engine.py             inference engine shared by API and evaluation
  inference_core.py     NumPy head, analytic Grad-CAM, OOD maths, quality checks
  evaluate.py           metrics.json via the serving path
  run_pipeline.py       one-command reproduction
artifacts/              ONNX backbones (chunked), head weights, OOD gate, metrics, training history
dashboard-api/          FastAPI service, integration tests, demo samples
dashboard/              React dashboard
setup.bat / start.bat   Windows helpers
```

## 8. Limitations (honest)

* The shipped models are trained on a **small substitute dataset** (236 ulcer frames from a limited number of video clips + Hyper-Kvasir normals). Two different sources can carry acquisition-specific cues; harmonisation and a clip-level split reduce but do not eliminate this. Results must not be read as clinical performance.
* Binary task only — no ulcer grading (Forrest/Sakita) and no lesion localisation.
* Frozen backbones, 5 epochs; raw 0–255 inputs to ResNet/VGG/DenseNet exactly as in the notebook (model-specific `preprocess_input` is a known improvement).
* The OOD gate catches clearly non-endoscopic inputs; it is not a guarantee against every out-of-domain endoscopic image (e.g. colonoscopy).

## 9. Future work

Fine-tune top backbone blocks · patient-level, multi-centre validation · ulcer grading · lesion localisation (detection/segmentation) · calibrated probabilities · temperature-scaled uncertainty · Docker deployment.

## References

Papers studied for this project: [`Research_Papers/`](Research_Papers/REFERENCES.md). Bundled normal-mucosa samples come from Hyper-Kvasir (CC BY 4.0).

Thesis bibliography plus: Selvaraju et al., *Grad-CAM*, ICCV 2017 · Lee et al., *A Simple Unified Framework for Detecting OOD Samples*, NeurIPS 2018 · Borgli et al., *HyperKvasir*, Scientific Data 2020.
