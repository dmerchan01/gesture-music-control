"""Helpers compartidos para HaGRIDv2: rutas, clases, anotaciones y recortes."""
import json
from pathlib import Path

from PIL import Image

# dataset paths
DATA_DIR = Path.home() / "Dataset/hagridv2"
ANN_DIR = DATA_DIR / "annotations"
IMG_DIR = DATA_DIR / "HaGRIDv2_dataset_512"

# project classes and splits
GESTURES = ["palm", "fist", "like", "dislike", "peace", "one"]
CLASSES = GESTURES + ["no_gesture"]
SPLITS = ["train", "val", "test"]

# crop settings
CROP_SIZE = 128   # lado del recorte final (px)
MARGIN = 1.2      # 20% de margen alrededor de la caja


def load_boxes(split, folder):
    """Load every hand box from one annotation file.

    Args:
        split: "train", "val" or "test".
        folder: gesture folder name (e.g. "palm" or "no_gesture").

    Returns:
        List of dicts, one per hand box.
    """
    with open(ANN_DIR / split / f"{folder}.json") as f:
        ann = json.load(f)

    rows = []
    for image_id, info in ann.items():
        for box_idx, ((x, y, w, h), label) in enumerate(zip(info["bboxes"], info["labels"])):
            rows.append({
                "split": split,
                "folder": folder,
                "image_id": image_id,
                "box_idx": box_idx,
                "user_id": info["user_id"],
                "label": label,
                "x": x, "y": y, "w": w, "h": h,
            })
    return rows


def crop_hand(row, size=CROP_SIZE, margin=MARGIN):
    """Recorta un cuadrado alrededor de la caja de la mano.

    El cuadrado se centra en la caja y, si se sale de la imagen, se
    desplaza hacia dentro (sin relleno negro).

    Args:
        row: fila de `boxes` o dict (necesita folder, image_id, x, y, w, h).
        size: lado del recorte de salida, en píxeles.
        margin: factor sobre el lado mayor de la caja.

    Returns:
        Imagen PIL RGB de size×size.
    """
    img = Image.open(IMG_DIR / row["folder"] / f"{row['image_id']}.jpg").convert("RGB")
    W, H = img.size

    # caja normalizada -> píxeles
    bx, by = row["x"] * W, row["y"] * H
    bw, bh = row["w"] * W, row["h"] * H

    # cuadrado centrado en la caja, nunca mayor que la imagen
    cx, cy = bx + bw / 2, by + bh / 2
    side = min(max(bw, bh) * margin, W, H)
    left, top = cx - side / 2, cy - side / 2

    # desplazar el cuadrado para que quede dentro de la imagen
    left = min(max(left, 0), W - side)
    top = min(max(top, 0), H - side)

    crop = img.crop((round(left), round(top), round(left + side), round(top + side)))
    return crop.resize((size, size), Image.BILINEAR)
