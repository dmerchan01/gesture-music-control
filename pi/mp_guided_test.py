"""Prueba guiada de MediaPipe por gesto, con ventana de la cámara (demo; no es parte del experimento).

Recorre los 7 gestos. Para cada uno:
  1. LISTO:      vista en vivo + instrucciones del gesto. Pulsa ENTER (o espacio) cuando estés listo.
  2. CUENTA:     3 s para poner el gesto.
  3. GRABANDO:   N s; muestra en vivo si detecta la mano y el % acumulado. Mueve la mano un poco.
  4. RESULTADO:  % de detección. ENTER = siguiente gesto · r = repetir este gesto.
Teclas en cualquier momento: q / Esc = salir · t = rotar 180°.

Guarda en results/mp_test/m<margen>/<gesto>/ (p. ej. m40/like/): imágenes anotadas (frame_XX.jpg, sin espejo) y los recortes
128×128 tal cual (crop_XX.png). Tras cada gesto actualiza results/mp_test/m<margen>/summary.csv
(con columna margin). Corridas con distinto margen no se pisan.

Uso (desde pi/, en el escritorio de la Pi):
    .venv/bin/python mp_guided_test.py
    .venv/bin/python mp_guided_test.py --seconds 10 --only fist like
"""
import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from picamera2 import Picamera2

from camera_preview import FINGERS
from mp_camera_test import hand_box, square_crop

HERE = Path(__file__).parent
OUT = HERE / "results" / "mp_test"

# (clase, instrucción en pantalla). Sin acentos: cv2.putText no los dibuja.
GESTURES = [
    ("palm", "Mano abierta, dedos juntos, palma hacia la camara"),
    ("fist", "Puno cerrado"),
    ("like", "Pulgar hacia ARRIBA, resto de dedos cerrados"),
    ("dislike", "Pulgar hacia ABAJO, resto de dedos cerrados"),
    ("peace", "V: indice y medio arriba"),
    ("one", "Solo el indice arriba"),
    ("no_gesture", "Mano relajada, sin hacer ningun gesto"),
]
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(img, s, org, scale=0.65, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def panel(img, h):
    """Franja oscura semitransparente arriba para el texto."""
    img[:h] = (img[:h] * 0.35).astype(np.uint8)


def save_summary(out, results):
    """Escribe <out>/summary.csv, mezclando con un resumen anterior (p. ej. con --only)."""
    path = out / "summary.csv"
    old = {}
    if path.exists():
        with open(path) as f:
            old = {row["gesture"]: row for row in csv.DictReader(f) if "gesture" in row}
    old.update(results)
    fields = ["gesture", "margin", "frames", "hand_frames", "detect_pct", "mp_median_ms", "mp_p95_ms", "saved"]
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for g in [g for g, _ in GESTURES if g in old]:
            wr.writerow({k: old[g].get(k, "") for k in fields})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=10)
    ap.add_argument("--countdown", type=float, default=3)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--save-every", type=int, default=30, help="guardar 1 de cada N cuadros con mano")
    ap.add_argument("--rotate", action="store_true", help="empezar rotando 180°")
    ap.add_argument("--only", nargs="*", help="probar solo estos gestos")
    args = ap.parse_args()

    out = OUT / f"m{round(args.margin * 100)}"   # una carpeta por margen
    gestures = [g for g in GESTURES if not args.only or g[0] in args.only]
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(HERE / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))

    cam = Picamera2()
    # "RGB888" en picamera2 = bytes B, G, R (lo que espera OpenCV)
    cam.configure(cam.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"}))
    cam.start()

    win = "Prueba guiada MediaPipe"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width * 3 // 2, args.height * 3 // 2)

    rotate = args.rotate
    results = {}                       # gesto -> dict con los números
    gi = 0                             # índice del gesto actual
    state, t_state = "ready", time.monotonic()
    t0_global = time.monotonic()
    n_frames = n_hands = saved = 0
    times = []
    quit_ = False

    while gi < len(gestures) and not quit_:
        name, instr = gestures[gi]
        bgr = cam.capture_array()
        if rotate:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        bgr = np.ascontiguousarray(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]

        t0 = time.perf_counter()
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                          int((time.monotonic() - t0_global) * 1000))
        mp_ms = (time.perf_counter() - t0) * 1000
        now = time.monotonic()
        elapsed = now - t_state

        # --- dibujo sobre la imagen sin espejo (es la que se guarda) ---
        view = bgr.copy()
        crop = None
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

        # --- transiciones de estado ---
        if state == "countdown" and elapsed >= args.countdown:
            state, t_state = "recording", now
            n_frames = n_hands = saved = 0
            times = []
            shutil.rmtree(out / name, ignore_errors=True)
            (out / name).mkdir(parents=True, exist_ok=True)
            elapsed = 0.0
        if state == "recording":
            n_frames += 1
            times.append(mp_ms)
            if crop is not None:
                n_hands += 1
                if n_hands % args.save_every == 1:
                    snap = view.copy()
                    snap[0:128, 0:128] = crop
                    cv2.imwrite(str(out / name / f"frame_{saved:02d}.jpg"), snap)
                    cv2.imwrite(str(out / name / f"crop_{saved:02d}.png"), crop)
                    saved += 1
            if elapsed >= args.seconds:
                t = np.array(times)
                results[name] = dict(gesture=name, margin=args.margin, frames=n_frames, hand_frames=n_hands,
                                     detect_pct=round(100 * n_hands / max(n_frames, 1), 1),
                                     mp_median_ms=round(float(np.median(t)), 1),
                                     mp_p95_ms=round(float(np.percentile(t, 95)), 1), saved=saved)
                print(f"{name:11s} detección {results[name]['detect_pct']:5.1f}% "
                      f"({n_hands}/{n_frames}) | MediaPipe mediana {results[name]['mp_median_ms']} ms")
                save_summary(out, {name: results[name]})   # se guarda ya, por si el script se corta después
                state, t_state = "result", now

        # --- vista en espejo + textos ---
        disp = cv2.flip(view, 1)
        if crop is not None:
            disp[h - 136:h - 8, w - 136:w - 8] = crop
            cv2.rectangle(disp, (w - 136, h - 136), (w - 8, h - 8), (0, 0, 255), 1)
        panel(disp, 95)
        text(disp, f"Gesto {gi + 1}/{len(gestures)}:  {name.upper()}", (12, 30), 0.9, (0, 255, 255))
        text(disp, instr, (12, 60), 0.6)
        hand_col = (0, 220, 0) if crop is not None else (0, 0, 255)
        text(disp, "MANO: SI" if crop is not None else "MANO: NO", (12, h - 15), 0.7, hand_col)

        if state == "ready":
            text(disp, "Colocate y revisa que se vea bien.  ENTER = empezar", (12, 87), 0.6, (0, 255, 0))
        elif state == "countdown":
            n = int(np.ceil(args.countdown - elapsed))
            text(disp, f"Pon el gesto... {n}", (12, 87), 0.6, (0, 255, 255))
            text(disp, str(n), (w // 2 - 30, h // 2 + 40), 4, (0, 255, 255), 8)
        elif state == "recording":
            pct = 100 * n_hands / max(n_frames, 1)
            text(disp, f"GRABANDO {args.seconds - elapsed:4.1f} s | detectada {pct:3.0f}% | "
                       "mueve la mano un poco", (12, 87), 0.55, (80, 80, 255))
            cv2.rectangle(disp, (0, 0), (w - 1, h - 1), (0, 0, 255), 6)
            frac = min(elapsed / args.seconds, 1)
            cv2.rectangle(disp, (0, 95), (int(w * frac), 102), (0, 0, 255), -1)
        elif state == "result":
            r = results[name]
            ok = r["detect_pct"] >= 90 or name == "no_gesture"
            col = (0, 220, 0) if ok else (0, 165, 255)
            text(disp, f"Detectada {r['detect_pct']}%  ->  ENTER = siguiente | r = repetir", (12, 87), 0.6, col)
            text(disp, f"{r['detect_pct']:.0f}%", (w // 2 - 80, h // 2 + 30), 2.5, col, 6)

        text(disp, f"MediaPipe {mp_ms:4.1f} ms", (w - 230, h - 145), 0.5)
        cv2.imshow(win, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            quit_ = True
        elif key == ord("t"):
            rotate = not rotate
        elif key in (13, 10, 32):           # ENTER / espacio
            if state == "ready":
                state, t_state = "countdown", now
            elif state == "result":
                gi += 1
                state, t_state = "ready", now
        elif key == ord("r") and state == "result":
            state, t_state = "countdown", now
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:   # ventana cerrada con la X
            quit_ = True

    cam.stop()
    cv2.destroyAllWindows()



if __name__ == "__main__":
    main()
