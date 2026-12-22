"""
fetch_normal_images.py
----------------------
Downloads NORMAL upper-GI endoscopy frames (Hyper-Kvasir, public, via Roboflow
Universe) and writes a compact zip next to this script:

    normal_upper_gi.zip   (pylorus, retroflex-stomach, z-line  ->  resized to 512 px)

Run once from the project folder:
    pip install roboflow pillow
    python fetch_normal_images.py
"""
import io
import random
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

API_KEY = "FBU9Ww7ftDjNB5qAas5r"
KEEP = {"pylorus", "retroflex-stomach", "z-line"}
HERE = Path(__file__).resolve().parent
OUT = HERE / "normal_upper_gi.zip"


def main():
    try:
        from roboflow import Roboflow
        from PIL import Image
    except ImportError:
        sys.exit("Run first:  pip install roboflow pillow")

    tmp = Path(tempfile.mkdtemp(prefix="hyperkvasir_"))
    print("Downloading Hyper-Kvasir (public) from Roboflow Universe ... this can take a few minutes")
    rf = Roboflow(api_key=API_KEY)
    ds = rf.workspace("simula").project("hyper-kvasir").version(1).download("folder", location=str(tmp / "hk"))
    root = Path(ds.location)

    imgs = [p for p in root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"} and p.parent.name.lower() in KEEP]
    print(f"Found {len(imgs)} normal upper-GI images")
    if not imgs:
        sys.exit(f"No images found for {KEEP}. Folders present: {sorted({p.parent.name for p in root.rglob('*.jpg')})}")
    random.Random(42).shuffle(imgs)

    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_STORED) as z:
        for i, p in enumerate(imgs):
            im = Image.open(p).convert("RGB")
            im.thumbnail((512, 512))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=90)
            z.writestr(f"{p.parent.name}/{p.parent.name}_{i:05d}.jpg", buf.getvalue())
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"Done -> {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
