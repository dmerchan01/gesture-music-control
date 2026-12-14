"""Quick start: run both trained models on 500 HaGRIDv2 crops, on any CPU.

No dataset, GPU, camera, or Raspberry Pi needed. The script:
  1. downloads the models and samples.npz from the GitHub Release if missing;
  2. classifies the 500 validation crops with the CNN and with HOG + SVM;
  3. prints accuracy, per-class accuracy, and time per crop, and checks that the
     scores match the reference scores computed on the training PC.

Usage (from the repository root):
    pip install -r pi/requirements-pi.txt
    python quick_start.py
    python quick_start.py --save examples.png   # also saves a grid of predictions (needs matplotlib)

These 500 crops are validation data; the test results in the report come from
the full test split (37,060 crops) and are not reproduced here.
"""
import argparse
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "pi"))
from pipelines import CLASSES, CNNPipeline, HogSvmPipeline  # noqa: E402

MODELS = ROOT / "pi" / "models"
RELEASE = "https://github.com/dmerchan01/gesture-music-control/releases/download/v1.0/"
FILES = ["gesture_cnn.onnx", "hog_svm.npz", "samples.npz"]


def download_missing():
    """Descarga del Release los archivos que falten en pi/models/."""
    MODELS.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        path = MODELS / name
        if not path.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(RELEASE + name, path)


def evaluate(name, model, crops, y, ref):
    """Clasifica todos los recortes, mide el tiempo y compara con la PC."""
    t0 = time.perf_counter()
    scores = np.stack([model.scores(c) for c in crops])
    ms = (time.perf_counter() - t0) / len(crops) * 1000
    pred = scores.argmax(1)
    acc = np.mean(pred == y) * 100
    per_class = [np.mean(pred[y == k] == k) * 100 for k in range(len(CLASSES))]
    same = np.mean(pred == ref.argmax(1)) * 100
    diff = np.abs(scores - ref).max()
    print(f"\n{name}")
    errors = int(np.sum(pred != y))
    print(f"  accuracy: {acc:.1f}% ({errors} error{'s' if errors != 1 else ''} in {len(y)} crops)")
    print("  per class: " + ", ".join(f"{c} {a:.0f}%" for c, a in zip(CLASSES, per_class)))
    print(f"  time per crop (full pipeline, 1 thread, no warm-up): {ms:.2f} ms")
    print(f"  same predictions as the training PC: {same:.1f}% (max |score diff| {diff:.1e})")
    return pred


def save_grid(path, crops, y, pred_cnn, pred_svm, n=24, seed=0):
    """Guarda una cuadrícula de ejemplos con la etiqueta real y ambas predicciones."""
    import matplotlib.pyplot as plt
    idx = np.random.default_rng(seed).choice(len(crops), n, replace=False)
    fig, axes = plt.subplots(4, n // 4, figsize=(n // 4 * 1.6, 4 * 2.15))
    for ax, i in zip(axes.flat, idx):
        ax.imshow(crops[i])
        ax.set_axis_off()
        ok_cnn = "" if pred_cnn[i] == y[i] else " ✗"
        ok_svm = "" if pred_svm[i] == y[i] else " ✗"
        ax.set_title(f"true: {CLASSES[y[i]]}\nCNN: {CLASSES[pred_cnn[i]]}{ok_cnn}\n"
                     f"SVM: {CLASSES[pred_svm[i]]}{ok_svm}", fontsize=6.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"\nsaved {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--save", metavar="PNG", help="save a grid of example predictions")
    args = ap.parse_args()

    download_missing()
    d = np.load(MODELS / "samples.npz")
    crops = d["crops"]
    y = np.array([CLASSES.index(c) for c in d["labels"]])
    print(f"{len(crops)} validation crops, {crops.shape[1]}x{crops.shape[2]} RGB, "
          f"from HaGRIDv2 subjects never used for training")

    pred_cnn = evaluate("CNN (MobileNetV3-Small, ONNX Runtime)",
                        CNNPipeline(MODELS / "gesture_cnn.onnx"), crops, y, d["ref_cnn"])
    pred_svm = evaluate("HOG + linear SVM",
                        HogSvmPipeline(MODELS / "hog_svm.npz"), crops, y, d["ref_svm"])
    if args.save:
        save_grid(args.save, crops, y, pred_cnn, pred_svm)


if __name__ == "__main__":
    main()
