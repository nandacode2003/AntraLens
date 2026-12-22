"""
ml/make_samples.py
------------------
Copies a random (seeded) subset of TEST-split images into dashboard-api/samples/
so the dashboard can demo real, labelled frames the models have never trained on.
Non-endoscopic control images (control_*.jpg) already in that folder are kept and
labelled "non-endoscopic" — they are used to demonstrate the OOD gate.

    python -m ml.make_samples --per-class 6
"""

import argparse
import json
import random
import shutil

from . import config
from .data import list_images

SAMPLES = config.REPO_ROOT / "dashboard-api" / "samples"
CONTROL_NOTES = {
    "control_coffee.jpg": "Cup of coffee (scikit-image sample, CC0)",
    "control_cat.jpg": "Cat photo (scikit-image sample, CC0)",
    "control_astronaut.jpg": "Portrait photo (NASA, public domain)",
    "control_rocket.jpg": "Rocket launch (NASA, public domain)",
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=6)
    args = ap.parse_args(argv)
    SAMPLES.mkdir(parents=True, exist_ok=True)
    for old in SAMPLES.glob("test_*"):
        old.unlink()
    rng = random.Random(7)
    entries = []
    items = list_images("test")
    for label_id, cls in enumerate(config.CLASS_NAMES):
        pool = [p for p, y in items if y == label_id]
        for i, p in enumerate(sorted(rng.sample(pool, args.per_class))):
            name = f"test_{cls}_{i + 1:02d}{p.suffix.lower()}"
            shutil.copy(p, SAMPLES / name)
            entries.append({"file": name, "label": cls, "split": "test", "note": f"Test split · original file {p.name}"})
    # interleave classes so the gallery is mixed
    abn = [e for e in entries if e["label"] == "abnormal"]
    nor = [e for e in entries if e["label"] == "normal"]
    mixed = [x for pair in zip(abn, nor) for x in pair]
    for f, note in CONTROL_NOTES.items():
        if (SAMPLES / f).exists():
            mixed.append({"file": f, "label": "non-endoscopic", "split": "control", "note": note})
    (SAMPLES / "samples.json").write_text(json.dumps({"samples": mixed}, indent=2))
    print(f"[samples] wrote {len(mixed)} samples to {SAMPLES}")


if __name__ == "__main__":
    main()
