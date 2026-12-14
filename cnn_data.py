"""Datos para la CNN (O2): Dataset de recortes, aumentos y pesos por clase.

Lee los recortes precalculados (data/crops/manifest.csv). Los aumentos se
aplican solo en train; val y test solo se normalizan.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.io import ImageReadMode, decode_image
from torchvision.transforms import v2
from torchvision.transforms.v2 import functional as F

from hagrid import CLASSES, CROP_SIZE

ROOT = Path(__file__).parent
CROPS_DIR = ROOT / "data/crops"

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

# normalización de ImageNet (la red viene preentrenada ahí)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class RandomDownscale(torch.nn.Module):
    """Reduce la resolución al azar y la devuelve al tamaño original.

    Simula manos pequeñas o lejanas en TODAS las clases, para que la
    nitidez no sea una pista de `no_gesture` (ver notebook 01).

    Args:
        p: probabilidad de aplicar la reducción.
        min_size, max_size: rango del lado intermedio (px).
        size: lado final (px).
    """

    def __init__(self, p=0.5, min_size=32, max_size=64, size=CROP_SIZE):
        super().__init__()
        self.p, self.min_size, self.max_size, self.size = p, min_size, max_size, size

    def forward(self, img):
        if torch.rand(1).item() >= self.p:
            return img
        s = int(torch.randint(self.min_size, self.max_size + 1, (1,)))
        img = F.resize(img, [s, s], antialias=True)
        return F.resize(img, [self.size, self.size], antialias=True)


def build_transform(train, downscale=True):
    """Transformación de un recorte uint8 (3, 128, 128) a tensor normalizado.

    Args:
        train: si True, aplica los aumentos de datos.
        downscale: si True (y train), incluye RandomDownscale.

    Returns:
        v2.Compose.
    """
    steps = []
    if train:
        steps += [
            v2.RandomHorizontalFlip(),            # mano izquierda/derecha: mismo gesto
            v2.RandomRotation(15),                # ±15°; nunca más (like ↔ dislike)
            v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.02),
        ]
        if downscale:
            steps.append(RandomDownscale())
        # sin volteo vertical: convertiría like en dislike
    steps += [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return v2.Compose(steps)


class CropDataset(Dataset):
    """Recortes de mano de un split.

    Args:
        split: "train", "val" o "test".
        transform: transformación por muestra (ver build_transform).
        manifest: DataFrame del manifiesto (si es None, se lee de root).
        root: carpeta de los recortes (data/crops o data/crops_unused).
    """

    def __init__(self, split, transform=None, manifest=None, root=CROPS_DIR):
        if manifest is None:
            manifest = pd.read_csv(root / "manifest.csv")
        part = manifest[manifest["split"] == split].reset_index(drop=True)
        self.root = root
        self.meta = part                                    # para análisis (tamaño, sujeto…)
        self.paths = part["path"].tolist()
        # etiquetas fuera de CLASSES (gestos no usados: ok, call, three) -> -1
        self.labels = torch.tensor(part["label"].map(CLASS_TO_IDX).fillna(-1).astype(int).to_numpy())
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = decode_image(str(self.root / self.paths[i]), mode=ImageReadMode.RGB)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def class_weights(labels):
    """Pesos n / (k · n_c), igual que class_weight="balanced" de sklearn.

    Args:
        labels: tensor de índices de clase (train).

    Returns:
        Tensor float32 de k pesos.
    """
    counts = torch.bincount(labels, minlength=len(CLASSES)).float()
    return counts.sum() / (len(CLASSES) * counts)


def make_loaders(batch_size=256, workers=16, downscale=True):
    """DataLoaders de train (con aumentos) y val (sin aumentos).

    Returns:
        train_loader, val_loader.
    """
    manifest = pd.read_csv(CROPS_DIR / "manifest.csv")
    train_ds = CropDataset("train", build_transform(True, downscale), manifest)
    val_ds = CropDataset("val", build_transform(False), manifest)
    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=True,
              persistent_workers=workers > 0)
    return (DataLoader(train_ds, shuffle=True, drop_last=True, **kw),
            DataLoader(val_ds, shuffle=False, **kw))
