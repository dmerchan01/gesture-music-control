"""Comprobación informal: CNN y HOG+SVM sobre los recortes de MediaPipe (demo; NO es el test).

Lee results/mp_test/m<margen>/<gesto>/crop_*.png (guardados por mp_guided_test.py, en BGR),
los pasa por los dos pipelines sin modificar y reporta por gesto: aciertos de cada modelo,
confianza mediana de la CNN (margen top1 − top2; 0 si se equivoca), cuántos pasan el umbral 15,
y la confianza mediana de la CNN en los 500 recortes de VAL de HaGRID (models/samples.npz) como
referencia. Guarda la tabla en results/mp_test/eval_crops.csv.

Uso (desde pi/):
    .venv/bin/python eval_mp_crops.py            # todas las carpetas m*/
    .venv/bin/python eval_mp_crops.py m40
"""
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

from pipelines import CLASSES, CNNPipeline, HogSvmPipeline, confidence

HERE = Path(__file__).parent
OUT = HERE / "results" / "mp_test"
THRESHOLD = 15


def main():
    runs = sys.argv[1:] or sorted(p.name for p in OUT.glob("m*") if p.is_dir())
    cnn = CNNPipeline(HERE / "models" / "gesture_cnn.onnx")
    hog = HogSvmPipeline(HERE / "models" / "hog_svm.npz")

    d = np.load(HERE / "models" / "samples.npz")
    val_conf = {}
    for k, g in enumerate(CLASSES):
        m = [confidence(d["ref_cnn"][i])[1] for i in np.nonzero(d["labels"] == g)[0]
             if confidence(d["ref_cnn"][i])[0] == k]
        val_conf[g] = float(np.median(m))

    rows = []
    for run in runs:
        print(f"\n== {run} ==")
        print(f"{'gesto':11s} {'n':>2s}  {'CNN':>5s}  {'HOG':>5s}  conf_CNN  >={THRESHOLD}  conf_val")
        tot = [0, 0, 0]
        for k, g in enumerate(CLASSES):
            files = sorted(glob.glob(str(OUT / run / g / "crop_*.png")))
            if not files:
                continue
            ok_c = ok_h = 0
            confs = []
            for f in files:
                crop = np.ascontiguousarray(cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2RGB))
                pc, mc = confidence(cnn.scores(crop))
                ph, _ = confidence(hog.scores(crop))
                ok_c += pc == k
                ok_h += ph == k
                confs.append(mc if pc == k else 0.0)
            n = len(files)
            med = float(np.median(confs))
            above = int(sum(c >= THRESHOLD for c in confs))
            print(f"{g:11s} {n:2d}  {ok_c:2d}/{n:<2d}  {ok_h:2d}/{n:<2d}  {med:8.1f}  {above:2d}/{n:<2d}  {val_conf[g]:8.1f}")
            rows.append(dict(run=run, gesture=g, n=n, cnn_ok=ok_c, hog_ok=ok_h,
                             cnn_conf_median=round(med, 1), cnn_above_thr=above,
                             val_conf_median=round(val_conf[g], 1)))
            tot[0] += n
            tot[1] += ok_c
            tot[2] += ok_h
        print(f"{'total':11s} {tot[0]:2d}  {tot[1]}/{tot[0]}  {tot[2]}/{tot[0]}")

    with open(OUT / "eval_crops.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\ntabla en {OUT / 'eval_crops.csv'}")


if __name__ == "__main__":
    main()
