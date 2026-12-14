"""Mide la latencia de los dos pipelines en la Raspberry Pi (O3).

Protocolo (predeclarado en la propuesta):
  - misma entrada para ambos: recorte RGB 128×128 uint8; el preprocesamiento
    (gris + HOG, o normalización) está DENTRO del tiempo medido;
  - 20 corridas de calentamiento + 500 medidas con time.perf_counter;
  - se reportan mediana y p95 (y media, mín., máx.);
  - se corre con 1 y con 4 hilos (un proceso por cada valor de --threads);
  - se anotan temperatura y throttling antes y después.

Antes de medir, comprueba que las predicciones en la Pi sean iguales a las de
la PC (samples.npz). Si no lo son, se detiene: medir un modelo distinto no sirve.

Uso (desde la carpeta pi/):
    python bench_latency.py --threads 1
    python bench_latency.py --threads 4
"""
import argparse
import os
import sys

# los hilos de NumPy/BLAS se fijan ANTES de importar numpy
_threads = "1"
for i, a in enumerate(sys.argv):
    if a == "--threads" and i + 1 < len(sys.argv):
        _threads = sys.argv[i + 1]
    elif a.startswith("--threads="):
        _threads = a.split("=", 1)[1]
for var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[var] = _threads

import json  # noqa: E402
import platform  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from datetime import datetime  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from pipelines import CLASSES, CNNPipeline, HogSvmPipeline, confidence  # noqa: E402

HERE = Path(__file__).parent
MODELS = HERE / "models"


def sh(cmd):
    """Salida de un comando del sistema, o None si no existe."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def read(path):
    try:
        return Path(path).read_text().strip("\x00\n ")
    except OSError:
        return None


def system_state():
    return {"temp": sh(["vcgencmd", "measure_temp"]),
            "throttled": sh(["vcgencmd", "get_throttled"]),
            "arm_freq": sh(["vcgencmd", "measure_clock", "arm"])}


def check_equivalence(name, model, crops, ref):
    """Compara los puntajes en la Pi con los de la PC en las mismas muestras."""
    scores = np.stack([model.scores(c) for c in crops])
    same = float(np.mean(scores.argmax(1) == ref.argmax(1)) * 100)
    diff = float(np.abs(scores - ref).max())
    print(f"  {name}: predicciones iguales a la PC {same:.1f}%, máx |Δ| {diff:.2e}")
    return same, diff


def measure(model, crops, warmup, runs):
    """Latencia (ms) del pipeline completo: uint8 -> puntajes -> clase y confianza."""
    n = len(crops)
    for i in range(warmup):
        confidence(model.scores(crops[i % n]))
    times = np.empty(runs)
    for i in range(runs):
        crop = crops[i % n]
        t0 = time.perf_counter()
        confidence(model.scores(crop))
        times[i] = (time.perf_counter() - t0) * 1000
    return {"median_ms": float(np.median(times)), "p95_ms": float(np.percentile(times, 95)),
            "mean_ms": float(times.mean()), "min_ms": float(times.min()), "max_ms": float(times.max()),
            "runs": runs, "warmup": warmup}


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threads", type=int, default=1, help="hilos (1 o 4)")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--cooldown", type=float, default=30,
                        help="segundos de pausa entre modelos (para que baje la temperatura)")
    args = parser.parse_args()

    samples = np.load(MODELS / "samples.npz")
    crops = samples["crops"]
    print(f"{len(crops)} recortes {crops.shape[1:]} {crops.dtype} | hilos = {args.threads}")

    svm = HogSvmPipeline(MODELS / "hog_svm.npz")
    cnn = CNNPipeline(MODELS / "gesture_cnn.onnx", threads=args.threads)

    print("Equivalencia con la PC:")
    eq = {"HOG+SVM": check_equivalence("HOG+SVM", svm, crops, samples["ref_svm"]),
          "CNN": check_equivalence("CNN", cnn, crops, samples["ref_cnn"])}
    if any(same < 100.0 for same, _ in eq.values()):
        sys.exit("ERROR: las predicciones no coinciden con la PC; no se mide la latencia.")

    import onnxruntime
    import PIL
    import skimage
    info = {"host": socket.gethostname(), "model": read("/proc/device-tree/model"),
            "machine": platform.machine(), "python": platform.python_version(),
            "numpy": np.__version__, "onnxruntime": onnxruntime.__version__,
            "scikit-image": skimage.__version__, "pillow": PIL.__version__,
            "governor": read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "threads": args.threads, "date": datetime.now().isoformat(timespec="seconds")}

    results = {"info": info, "equivalence": {k: {"same_pred_pct": s, "max_abs_diff": d}
                                             for k, (s, d) in eq.items()}, "latency": {}}
    for name, model in [("HOG+SVM", svm), ("CNN", cnn)]:
        before = system_state()
        lat = measure(model, crops, args.warmup, args.runs)
        after = system_state()
        results["latency"][name] = {**lat, "state_before": before, "state_after": after}
        print(f"{name:8s} mediana {lat['median_ms']:7.2f} ms | p95 {lat['p95_ms']:7.2f} ms | "
              f"{before['temp']} -> {after['temp']} | throttled {after['throttled']}")
        if name == "HOG+SVM" and args.cooldown > 0:
            time.sleep(args.cooldown)

    out = HERE / "results" / f"latency_{info['host']}_t{args.threads}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"guardado: {out}")
    print(f"Regla: mediana de la CNN <= 50 ms -> "
          f"{'CUMPLE' if results['latency']['CNN']['median_ms'] <= 50 else 'NO CUMPLE'}")


if __name__ == "__main__":
    main()
