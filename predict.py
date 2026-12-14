"""Puntajes de HOG + SVM y de la CNN (3 semillas) sobre un split de un manifiesto.

Salida: data/preds/<tag>_<split>.npz con
    svm       float32 (n, 7)     puntajes f(x) del SVM, columnas en orden CLASSES
    cnn       float32 (3, n, 7)  logits de la CNN, una fila por semilla
    cnn_runs  str     (3,)       nombres de las corridas de la CNN
    label     str     (n,)       etiqueta (puede ser un gesto no usado: ok, call, three)
    size      float32 (n,)       tamaño de la caja, sqrt(w·h) normalizado
    user_id   str     (n,)       sujeto
    path      str     (n,)       ruta del recorte

Test está protegido: solo se evalúa con --test (una sola vez, en O3).

Uso:
    python predict.py --crops data/crops --split val
    python predict.py --crops data/crops_unused --split val
    python predict.py --crops data/crops --split test --test       # O3
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import cnn_data
from hagrid import CLASSES
from hog_features import hog_features
from train_cnn import RUNS_DIR, build_model
from train_svm import MODEL_PATH

ROOT = Path(__file__).parent
PREDS_DIR = ROOT / "data/preds"
CNN_RUNS = ["lr1e-3_ds", "lr1e-3_ds_s1", "lr1e-3_ds_s2"]   # configuración elegida, 3 semillas


def svm_scores(part, root, workers):
    """Puntajes f(x) del SVM, con columnas reordenadas a CLASSES."""
    with ProcessPoolExecutor(workers) as ex:
        X = np.stack(list(tqdm(ex.map(partial(hog_features, root=root), part["path"], chunksize=512),
                               total=len(part), desc="HOG")))
    model = joblib.load(MODEL_PATH)
    classes = list(model.classes_)                       # sklearn las ordena alfabéticamente
    scores = model.decision_function(X)
    return scores[:, [classes.index(c) for c in CLASSES]].astype(np.float32)


@torch.no_grad()
def cnn_logits(dataset, run, workers, device):
    """Logits de una corrida de la CNN sobre un dataset."""
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(RUNS_DIR / run / "best.pt", map_location=device))
    model = model.to(device).to(memory_format=torch.channels_last).eval()
    loader = DataLoader(dataset, batch_size=512, num_workers=workers)
    out = [model(x.to(device).to(memory_format=torch.channels_last)).cpu()
           for x, _ in tqdm(loader, desc=run)]
    return torch.cat(out).numpy().astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--crops", type=Path, default=ROOT / "data/crops",
                        help="carpeta de recortes con su manifest.csv")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--test", action="store_true",
                        help="permite evaluar test (solo para la evaluación final de O3)")
    parser.add_argument("--workers", type=int, default=min(16, os.cpu_count()))
    args = parser.parse_args()

    if args.split == "test" and not args.test:
        parser.error("test está protegido: usa --test solo para la evaluación final (O3)")

    root = args.crops.resolve()
    manifest = pd.read_csv(root / "manifest.csv")
    part = manifest[manifest["split"] == args.split].reset_index(drop=True)
    print(f"{root.name}/{args.split}: {len(part):,} recortes")

    scores = svm_scores(part, root, args.workers)

    device = torch.device("cuda")
    dataset = cnn_data.CropDataset(args.split, cnn_data.build_transform(False), manifest, root=root)
    logits = np.stack([cnn_logits(dataset, run, args.workers, device) for run in CNN_RUNS])

    PREDS_DIR.mkdir(parents=True, exist_ok=True)
    out = PREDS_DIR / f"{root.name}_{args.split}.npz"
    np.savez(out, svm=scores, cnn=logits, cnn_runs=np.array(CNN_RUNS),
             label=part["label"].to_numpy(str),
             size=np.sqrt(part["w"] * part["h"]).to_numpy(np.float32),
             user_id=part["user_id"].to_numpy(str), path=part["path"].to_numpy(str))
    print(f"guardado: {out}")


if __name__ == "__main__":
    main()
