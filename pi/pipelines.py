"""Los dos pipelines de inferencia, tal como corren en la Raspberry Pi.

Ambos reciben LA MISMA entrada: un recorte RGB 128×128 uint8 con forma (H, W, 3),
y devuelven 7 puntajes en el orden de CLASSES. Todo el preprocesamiento está
dentro de `scores`, así que se mide en la latencia.

Dependencias: numpy, pillow, scikit-image, onnxruntime (sin PyTorch ni sklearn).
"""
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.feature import hog

CLASSES = ["palm", "fist", "like", "dislike", "peace", "one", "no_gesture"]


class HogSvmPipeline:
    """Gris -> 64×64 -> HOG -> StandardScaler -> w·x + b (igual que en el entrenamiento)."""

    def __init__(self, path):
        d = np.load(Path(path))
        self.mean, self.scale = d["mean"], d["scale"]
        self.coef, self.intercept = d["coef"], d["intercept"]
        self.size = int(d["hog_size"])
        self.hog_params = dict(orientations=int(d["hog_orientations"]),
                               pixels_per_cell=(int(d["hog_pixels_per_cell"]),) * 2,
                               cells_per_block=(int(d["hog_cells_per_block"]),) * 2,
                               block_norm="L2-Hys", feature_vector=True)

    def scores(self, crop):
        img = Image.fromarray(crop).convert("L").resize((self.size, self.size), Image.BILINEAR)
        x = hog(np.asarray(img, dtype=np.float32) / 255, **self.hog_params).astype(np.float32)
        x = (x - self.mean) / self.scale
        return self.coef @ x + self.intercept


class CNNPipeline:
    """MobileNetV3-Small en ONNX Runtime (CPU); la normalización va dentro del grafo."""

    def __init__(self, path, threads=1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def scores(self, crop):
        return self.session.run(None, {self.input: crop[None]})[0][0]


def confidence(scores):
    """Clase predicha y margen entre los dos puntajes más altos (como en O3)."""
    top2 = np.sort(scores.astype(np.float64))[-2:]
    return int(np.argmax(scores)), float(top2[1] - top2[0])
