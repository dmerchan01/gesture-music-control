"""Entrena y guarda el baseline final de O1: HOG + StandardScaler + LinearSVC.

Usa el C elegido en val en el notebook 02 (C = 0.003). Guarda el pipeline
completo (escalado + SVM) en data/models/hog_svm.joblib.

Uso:
    python train_svm.py
"""
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

ROOT = Path(__file__).parent
HOG_DIR = ROOT / "data/hog"
MODEL_PATH = ROOT / "data/models/hog_svm.joblib"

BEST_C = 0.003   # elegido en val (notebook 02, barrido de C)


def main():
    train = np.load(HOG_DIR / "train.npz")
    val = np.load(HOG_DIR / "val.npz")

    model = make_pipeline(
        StandardScaler(),
        LinearSVC(C=BEST_C, class_weight="balanced", dual=False,
                  max_iter=2000, random_state=0),
    )
    t0 = time.perf_counter()
    model.fit(train["X"], train["y"])
    print(f"entrenado en {time.perf_counter() - t0:.0f} s")

    pred = model.predict(val["X"])
    print(f"val: bal_acc {balanced_accuracy_score(val['y'], pred):.4f}  "
          f"macro_f1 {f1_score(val['y'], pred, average='macro'):.4f}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"guardado: {MODEL_PATH}")


if __name__ == "__main__":
    main()
