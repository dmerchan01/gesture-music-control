"""Prueba de cámara + MediaPipe (paso previo a la demo; no es parte del experimento).

Captura cuadros de la AI Camera (IMX500) con picamera2, detecta la mano con el
HandLandmarker de MediaPipe (API Tasks) y reporta:
  - % de cuadros con mano detectada,
  - latencia de MediaPipe por cuadro (mediana, p95),
  - unas imágenes de ejemplo con la caja y el recorte 128×128 en results/mp_test/.

Uso (desde pi/, con el venv activado):
    python mp_camera_test.py --seconds 15
    python mp_camera_test.py --seconds 10 --tag palm   # guarda en results/mp_test/palm/
"""
import argparse
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from picamera2 import Picamera2

HERE = Path(__file__).parent


def hand_box(landmarks, w, h):
    """Caja (x0, y0, x1, y1) en píxeles que envuelve los 21 puntos de la mano."""
    xs = np.array([p.x for p in landmarks]) * w
    ys = np.array([p.y for p in landmarks]) * h
    return xs.min(), ys.min(), xs.max(), ys.max()


def square_crop(box, w, h, margin):
    """Cuadrado con margen alrededor de la caja, desplazado hacia dentro de la imagen.

    margin = fracción añadida al lado mayor de la caja (PENDIENTE confirmar que es la
    misma definición que en el entrenamiento en la PC).
    """
    x0, y0, x1, y1 = box
    side = max(x1 - x0, y1 - y0) * (1 + margin)
    side = min(side, w, h)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left = int(round(np.clip(cx - side / 2, 0, w - side)))
    top = int(round(np.clip(cy - side / 2, 0, h - side)))
    s = int(round(side))
    return left, top, left + s, top + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=30, help="guardar 1 de cada N cuadros con mano")
    ap.add_argument("--tag", default="", help="nombre del gesto; las imágenes van a results/mp_test/<tag>/")
    args = ap.parse_args()

    out_dir = HERE / "results" / "mp_test" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    options = vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(HERE / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1)
    landmarker = vision.HandLandmarker.create_from_options(options)

    cam = Picamera2()
    # "RGB888" en picamera2 entrega los bytes en orden B, G, R -> se invierte abajo
    cam.configure(cam.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"}))
    cam.start()
    time.sleep(1)  # que se estabilicen exposición y balance de blancos

    n_frames = n_hands = saved = 0
    times = []
    t_start = time.monotonic()
    print(f"Capturando {args.seconds:.0f} s: muestra la mano a la cámara...")
    while time.monotonic() - t_start < args.seconds:
        frame = cam.capture_array()[:, :, ::-1].copy()  # BGR -> RGB
        h, w = frame.shape[:2]
        t0 = time.perf_counter()
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=frame),
                                          int((time.monotonic() - t_start) * 1000))
        times.append((time.perf_counter() - t0) * 1000)
        n_frames += 1
        if not res.hand_landmarks:
            continue
        n_hands += 1
        if n_hands % args.save_every == 1:
            box = hand_box(res.hand_landmarks[0], w, h)
            crop_box = square_crop(box, w, h, args.margin)
            img = Image.fromarray(frame)
            crop = img.crop(crop_box).resize((128, 128), Image.BILINEAR)
            draw = ImageDraw.Draw(img)
            draw.rectangle(box, outline=(0, 255, 0), width=2)
            draw.rectangle(crop_box, outline=(255, 0, 0), width=2)
            img.paste(crop, (0, 0))
            img.save(out_dir / f"frame_{saved:02d}.jpg", quality=90)
            saved += 1

    cam.stop()
    elapsed = time.monotonic() - t_start
    t = np.array(times)
    print(f"cuadros: {n_frames} ({n_frames / elapsed:.1f} fps de todo el lazo)")
    print(f"mano detectada en {n_hands} cuadros ({100 * n_hands / max(n_frames, 1):.0f}%)")
    print(f"MediaPipe por cuadro: mediana {np.median(t):.1f} ms | p95 {np.percentile(t, 95):.1f} ms")
    print(f"{saved} imágenes guardadas en {out_dir}")


if __name__ == "__main__":
    main()
