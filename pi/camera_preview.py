"""Vista previa en vivo de la cámara para enfocarla y probar la detección de la mano.

Muestra en una ventana:
  - la imagen de la cámara (en espejo, como un espejo normal, solo para verla cómoda),
  - los 21 puntos de la mano de MediaPipe, la caja verde de los puntos y en rojo el
    recorte cuadrado que recibirían los modelos (20% de margen),
  - el recorte 128×128 en la esquina,
  - NITIDEZ: varianza del Laplaciano (más alto = más enfocado); úsala al girar el anillo,
  - fps del lazo y ms de MediaPipe.

Teclas:  q / Esc = salir · r = rotar 180° · s = guardar captura en results/preview/

Uso (desde pi/, con el venv activado, en el escritorio de la Pi):
    python camera_preview.py
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from picamera2 import Picamera2

from mp_camera_test import hand_box, square_crop

HERE = Path(__file__).parent

# conexiones entre los 21 puntos (dedos y palma), para dibujar el esqueleto
FINGERS = [(0, 1, 2, 3, 4), (0, 5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (0, 17, 18, 19, 20),
           (5, 9, 13, 17)]


def sharpness(gray):
    """Varianza del Laplaciano: los bordes nítidos dan valores grandes; lo borroso, pequeños."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--rotate", action="store_true", help="empezar rotando 180°")
    args = ap.parse_args()

    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(HERE / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))

    cam = Picamera2()
    # "RGB888" en picamera2 = bytes en orden B, G, R: justo lo que espera OpenCV para mostrar
    cam.configure(cam.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"}))
    cam.start()

    rotate = args.rotate
    snap_dir = HERE / "results" / "preview"
    t_start = time.monotonic()
    t_prev = t_start
    fps = 0.0
    win = "Camara (q = salir, r = rotar, s = guardar)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)

    while True:
        bgr = cam.capture_array()
        if rotate:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        bgr = np.ascontiguousarray(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        t0 = time.perf_counter()
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                          int((time.monotonic() - t_start) * 1000))
        mp_ms = (time.perf_counter() - t0) * 1000

        view = bgr.copy()
        sharp = sharpness(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        if res.hand_landmarks:
            lm = res.hand_landmarks[0]
            pts = [(int(p.x * w), int(p.y * h)) for p in lm]
            for chain in FINGERS:
                for a, b in zip(chain, chain[1:]):
                    cv2.line(view, pts[a], pts[b], (255, 255, 255), 2)
            for p in pts:
                cv2.circle(view, p, 3, (0, 200, 255), -1)
            box = hand_box(lm, w, h)
            x0, y0, x1, y1 = square_crop(box, w, h, args.margin)
            cv2.rectangle(view, (int(box[0]), int(box[1])), (int(box[2]), int(box[3])), (0, 255, 0), 1)
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 0, 255), 2)
            crop = cv2.resize(bgr[y0:y1, x0:x1], (128, 128), interpolation=cv2.INTER_LINEAR)
            hand_txt = "MANO: si"
        else:
            crop = None
            hand_txt = "MANO: no"

        # se muestra en espejo (como mirarse al espejo); el procesamiento usa la imagen sin voltear
        view = cv2.flip(view, 1)
        if crop is not None:
            view[8:136, 8:136] = crop
            cv2.rectangle(view, (8, 8), (136, 136), (0, 0, 255), 1)

        now = time.monotonic()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        color = (0, 200, 0) if sharp > 100 else (0, 165, 255) if sharp > 30 else (0, 0, 255)
        lines = [(f"NITIDEZ {sharp:6.0f}", color), (hand_txt, (255, 255, 255)),
                 (f"{fps:4.1f} fps | MediaPipe {mp_ms:4.1f} ms", (255, 255, 255))]
        for i, (txt, col) in enumerate(lines):
            y = h - 70 + 25 * i
            cv2.putText(view, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4)
            cv2.putText(view, txt, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)

        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            rotate = not rotate
        if key == ord("s"):
            snap_dir.mkdir(parents=True, exist_ok=True)
            name = snap_dir / f"snap_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(name), view)
            print(f"guardado: {name}")

    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
