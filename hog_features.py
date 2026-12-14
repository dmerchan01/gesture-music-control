"""Calcula los rasgos HOG de los recortes precalculados (baseline O1).

Cada recorte RGB de 128×128 se pasa a gris, se reduce a 64×64 y se
describe con HOG (Dalal & Triggs): celdas de 8×8, bloques de 2×2 y
9 orientaciones -> 7·7·2·2·9 = 1,764 rasgos.

Salida: data/hog/{train,val,test}.npz con
    X        float32 (n, 1764)  rasgos HOG
    y        str     (n,)       etiqueta
    user_id  str     (n,)       sujeto (para análisis por sujeto)
    path     str     (n,)       ruta del recorte (relativa a data/crops)

Uso:
    python hog_features.py
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from skimage.feature import hog
from tqdm import tqdm

import hagrid

ROOT = Path(__file__).parent
CROPS_DIR = ROOT / "data/crops"
OUT_DIR = ROOT / "data/hog"

HOG_SIZE = 64   # lado de la imagen en gris que entra a HOG (px)
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2),
                  block_norm="L2-Hys", feature_vector=True)


def hog_features(path, root=CROPS_DIR):
    """Rasgos HOG de un recorte.

    Args:
        path: ruta del recorte, relativa a root.
        root: carpeta de los recortes.

    Returns:
        Vector float32 de 1,764 rasgos.
    """
    img = Image.open(root / path).convert("L").resize((HOG_SIZE, HOG_SIZE), Image.BILINEAR)
    return hog(np.asarray(img, dtype=np.float32) / 255, **HOG_PARAMS).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="procesos en paralelo (por defecto, todos los hilos)")
    args = parser.parse_args()

    manifest = pd.read_csv(CROPS_DIR / "manifest.csv")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for split in hagrid.SPLITS:
        part = manifest[manifest["split"] == split]
        with ProcessPoolExecutor(args.workers) as ex:
            feats = list(tqdm(ex.map(hog_features, part["path"], chunksize=512),
                              total=len(part), desc=split))
        X = np.stack(feats)
        np.savez(OUT_DIR / f"{split}.npz", X=X,
                 y=part["label"].to_numpy(str), user_id=part["user_id"].to_numpy(str),
                 path=part["path"].to_numpy(str))
        print(f"{split}: X {X.shape} -> {OUT_DIR / f'{split}.npz'}")


if __name__ == "__main__":
    main()
