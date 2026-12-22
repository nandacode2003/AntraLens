"""
ml/run_pipeline.py
------------------
One command that reproduces every deployable artefact from the raw dataset:

    1. dataset checks      split counts + MD5 leakage check     (notebook cells 1, 6)
    2. export backbones    Keras ImageNet backbones -> ONNX
    3. train heads         ResNet50 / DenseNet121 / VGG16 / EfficientNetV2B2 (notebook cell 10)
    4. fit OOD gate        Mahalanobis detector on ResNet50 features
    5. evaluate            demo samples + all models + 3 ensembles on the test split -> metrics.json
    6. package             chunk ONNX files (<25 MB each) + manifest

Usage:
    python -m ml.run_pipeline --dataset "path/to/dataset peptic ulcer"            # CPU (cached features)
    python -m ml.run_pipeline --dataset "/content/drive/MyDrive/dataset peptic ulcer" --mode full   # Colab GPU
"""

import argparse
import json
import os
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", help="folder with train/valid/test/{abnormal,normal}")
    ap.add_argument("--mode", choices=["cached", "full"], default="cached")
    ap.add_argument("--skip-export", action="store_true")
    args = ap.parse_args()
    if args.dataset:
        os.environ["PUD_DATASET_DIR"] = args.dataset

    from . import config, data, evaluate, export_onnx, fit_ood, make_samples, train

    t0 = time.time()
    print("== 1/6 dataset checks ==")
    print(json.dumps({"counts": data.split_counts(), "integrity": data.integrity_report()}, indent=2))

    if not args.skip_export:
        print("== 2/6 export backbones to ONNX ==")
        for name in config.BACKBONES:
            export_onnx.export_backbone(name)

    print(f"== 3/6 train heads ({args.mode}) ==")
    for name in config.BACKBONES:
        (train.train_cached if args.mode == "cached" else train.train_full)(name)

    print("== 4/6 OOD gate ==")
    if args.mode == "full":                      # features are only cached in cached mode
        train.extract_features(config.OOD_FEATURE_BACKBONE, n_views=0)
    fit_ood.main()

    print("== 5/6 demo samples + evaluate ==")
    make_samples.main([])
    evaluate.main()

    print("== 6/6 package ==")
    export_onnx.chunk_artifacts()
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
