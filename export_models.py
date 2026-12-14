"""Exporta los dos modelos finales para la Raspberry Pi y verifica que no cambien.

Ambos pipelines reciben LA MISMA entrada: un recorte RGB 128×128 uint8 (H, W, 3).
    pi/models/gesture_cnn.onnx  CNN (MobileNetV3-Small, semilla 0) en fp32; la
                                normalización de ImageNet va dentro del grafo.
    pi/models/hog_svm.npz       StandardScaler + LinearSVC como arreglos
                                (media, escala, w, b), columnas en orden CLASSES.
    pi/models/samples.npz       500 recortes de VAL (uint8) con su etiqueta y las
                                predicciones de referencia de esta PC, para
                                comprobar en la Pi que todo da igual.

No hay cuantización: todo es fp32, igual que en la evaluación.
La verificación compara los modelos exportados con los originales en los
mismos recortes (puntajes y predicciones).

Uso:
    python export_models.py
"""
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from PIL import Image

import cnn_data
from hagrid import CLASSES
from hog_features import HOG_PARAMS, HOG_SIZE, hog_features
from pi.pipelines import CNNPipeline, HogSvmPipeline
from train_cnn import RUNS_DIR, build_model
from train_svm import MODEL_PATH

ROOT = Path(__file__).parent
OUT_DIR = ROOT / "pi/models"
CNN_RUN = "lr1e-3_ds"          # semilla 0 de la configuración elegida
N_SAMPLES = 500


class CNNWithPreprocessing(torch.nn.Module):
    """uint8 (1, 128, 128, 3) -> logits (1, 7), con la normalización dentro."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(cnn_data.IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(cnn_data.IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.permute(0, 3, 1, 2).float() / 255.0
        return self.model((x - self.mean) / self.std)


def export_cnn(path):
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS_DIR / CNN_RUN / "best.pt", map_location="cpu"))
    wrapped = CNNWithPreprocessing(model).eval()
    dummy = torch.zeros(1, 128, 128, 3, dtype=torch.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(wrapped, dummy, path, dynamo=False, opset_version=17,
                          input_names=["crop_uint8"], output_names=["logits"])
    return wrapped


def export_svm(path):
    pipe = joblib.load(MODEL_PATH)
    scaler, svm = pipe[0], pipe[1]
    order = [list(svm.classes_).index(c) for c in CLASSES]   # sklearn ordena alfabéticamente
    np.savez(path,
             mean=scaler.mean_.astype(np.float64), scale=scaler.scale_.astype(np.float64),
             coef=svm.coef_[order].astype(np.float64), intercept=svm.intercept_[order].astype(np.float64),
             classes=np.array(CLASSES), hog_size=HOG_SIZE,
             hog_orientations=HOG_PARAMS["orientations"],
             hog_pixels_per_cell=HOG_PARAMS["pixels_per_cell"][0],
             hog_cells_per_block=HOG_PARAMS["cells_per_block"][0])
    return pipe, order


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch_cnn = export_cnn(OUT_DIR / "gesture_cnn.onnx")
    sk_pipe, order = export_svm(OUT_DIR / "hog_svm.npz")

    # recortes de VAL (test sigue cerrado), al azar pero reproducibles
    manifest = pd.read_csv(cnn_data.CROPS_DIR / "manifest.csv")
    val = manifest[manifest["split"] == "val"].sample(N_SAMPLES, random_state=0)
    crops = np.stack([np.asarray(Image.open(cnn_data.CROPS_DIR / p).convert("RGB")) for p in val["path"]])
    labels = val["label"].to_numpy(str)

    # originales (PyTorch y scikit-learn)
    with torch.no_grad():
        ref_cnn = torch_cnn(torch.from_numpy(crops)).numpy()
    X = np.stack([hog_features(p) for p in val["path"]])
    ref_svm = sk_pipe.decision_function(X)[:, order]

    # exportados, con el MISMO código que usará la Pi
    cnn = CNNPipeline(OUT_DIR / "gesture_cnn.onnx", threads=1)
    svm = HogSvmPipeline(OUT_DIR / "hog_svm.npz")
    exp_cnn = np.stack([cnn.scores(c) for c in crops])
    exp_svm = np.stack([svm.scores(c) for c in crops])

    print(f"CNN: máx |Δ logits| = {np.abs(exp_cnn - ref_cnn).max():.2e}, "
          f"predicciones iguales {np.mean(exp_cnn.argmax(1) == ref_cnn.argmax(1)) * 100:.1f}%")
    print(f"SVM: máx |Δ f(x)|   = {np.abs(exp_svm - ref_svm).max():.2e}, "
          f"predicciones iguales {np.mean(exp_svm.argmax(1) == ref_svm.argmax(1)) * 100:.1f}%")
    acc_cnn = np.mean(np.array(CLASSES)[exp_cnn.argmax(1)] == labels) * 100
    acc_svm = np.mean(np.array(CLASSES)[exp_svm.argmax(1)] == labels) * 100
    print(f"accuracy en las {N_SAMPLES} muestras: CNN {acc_cnn:.1f}%  SVM {acc_svm:.1f}%")

    np.savez_compressed(OUT_DIR / "samples.npz", crops=crops, labels=labels,
                        ref_cnn=exp_cnn, ref_svm=exp_svm, paths=val["path"].to_numpy(str))
    for f in sorted(OUT_DIR.iterdir()):
        print(f"  {f.relative_to(ROOT)}  {f.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
