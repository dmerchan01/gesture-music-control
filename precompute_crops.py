"""Precalcula los recortes de mano de HaGRIDv2 y escribe el manifiesto.

Uso:
    python precompute_crops.py              # todas las cajas de las 7 clases
    python precompute_crops.py --limit 200  # prueba corta con 200 cajas al azar
    # gestos NO usados (activaciones falsas), solo val y test, en otra carpeta:
    python precompute_crops.py --folders ok call three --splits val test --out data/crops_unused
"""
import argparse
import os
import random
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from tqdm import tqdm

import hagrid

OUT_DIR = Path(__file__).parent / "data/crops"


def crop_path(row):
    """Ruta relativa (dentro de la carpeta de salida) del recorte de una caja."""
    return Path(row["split"]) / row["label"] / f"{row['image_id']}_{row['box_idx']}.png"


def save_crop(row, out_dir=OUT_DIR):
    """Recorta una caja y la guarda como PNG; salta las que ya existen.

    Args:
        row: dict de `hagrid.load_boxes`.
        out_dir: carpeta de salida.

    Returns:
        Ruta relativa del recorte, como texto.
    """
    rel = crop_path(row)
    path = out_dir / rel
    if not path.exists():
        # escribir a un temporal y renombrar: un corte a mitad no deja PNG dañados
        tmp = path.with_name(path.stem + ".tmp")
        hagrid.crop_hand(row).save(tmp, format="PNG")
        tmp.replace(path)
    return str(rel)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, default=None,
                        help="procesar solo N cajas al azar (prueba)")
    parser.add_argument("--workers", type=int, default=os.cpu_count(),
                        help="procesos en paralelo (por defecto, todos los hilos)")
    parser.add_argument("--folders", nargs="+", default=hagrid.CLASSES,
                        help="carpetas de gestos (por defecto, las 7 clases del proyecto)")
    parser.add_argument("--splits", nargs="+", default=hagrid.SPLITS)
    parser.add_argument("--out", type=Path, default=OUT_DIR, help="carpeta de salida")
    args = parser.parse_args()
    out_dir = args.out.resolve()

    # una fila por caja
    rows = [r for split in args.splits for folder in args.folders
            for r in hagrid.load_boxes(split, folder)]
    if args.limit:
        rows = random.Random(0).sample(rows, args.limit)
    print(f"{len(rows):,} cajas -> {out_dir}")

    # carpetas de salida
    for split, label in {(r["split"], r["label"]) for r in rows}:
        (out_dir / split / label).mkdir(parents=True, exist_ok=True)

    # recortes en paralelo
    with ProcessPoolExecutor(args.workers) as ex:
        paths = list(tqdm(ex.map(partial(save_crop, out_dir=out_dir), rows, chunksize=256), total=len(rows)))

    # manifiesto
    manifest = pd.DataFrame(rows)
    manifest["path"] = paths
    manifest.to_csv(out_dir / "manifest.csv", index=False)
    print(f"manifiesto: {out_dir / 'manifest.csv'}")


if __name__ == "__main__":
    main()
