"""Demo en vivo: control de música por gestos (demo; no es parte del experimento).

Cada cuadro: cámara -> MediaPipe (dónde está la mano) -> recorte cuadrado 128×128 (margen 40 %)
-> CNN (qué gesto es y con qué confianza) -> si el mismo gesto se mantiene seguro varios cuadros,
se ejecuta el comando de MPD con `mpc`.

Reglas para no disparar comandos por error:
  - confianza (puntaje 1.º − 2.º de la CNN) >= umbral del gesto (15 por defecto),
  - el mismo gesto en N cuadros seguidos (--frames, 5 por defecto),
  - pausa tras cada comando (--cooldown, 1 s),
  - palm / fist / peace / one se ejecutan UNA vez: para repetirlos hay que bajar la mano o cambiar
    de gesto (N cuadros, para que un parpadeo de la confianza no lo repita). like / dislike se repiten mientras se mantengan (cada pausa sube/baja otro 10 %).

Teclas: q / Esc = salir · t = rotar 180° · d = activar/desactivar comandos (modo prueba)
        s = guardar captura en results/demo/

Uso (desde pi/, en el escritorio de la Pi):
    .venv/bin/python demo.py
    .venv/bin/python demo.py --thr like=8          # umbral propio para un gesto
    .venv/bin/python demo.py --dry-run             # sin mandar comandos a MPD
"""
import argparse
import subprocess
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np

import mediapipe as mp
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision
from picamera2 import Picamera2

from camera_preview import FINGERS
from mp_camera_test import hand_box, square_crop
from pipelines import CLASSES, CNNPipeline, confidence

HERE = Path(__file__).parent

# gesto -> (comando mpc, texto en pantalla, ¿se repite si se mantiene?)
ACTIONS = {
    "palm": (["toggle"], "PLAY / PAUSA", False),
    "fist": (["stop"], "STOP", False),
    "like": (["volume", "+10"], "VOLUMEN +10", True),
    "dislike": (["volume", "-10"], "VOLUMEN -10", True),
    "peace": (["next"], "SIGUIENTE", False),
    "one": (["prev"], "ANTERIOR", False),
}
FONT = cv2.FONT_HERSHEY_SIMPLEX


def ascii_(s):
    """cv2.putText no dibuja acentos ni guiones largos: se pasan a ASCII."""
    s = s.replace("–", "-").replace("—", "-")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def text(img, s, org, scale=0.6, color=(255, 255, 255), thick=2):
    cv2.putText(img, s, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def mpc(*args):
    """Corre `mpc` y devuelve (canción, estado, volumen) a partir de su salida."""
    try:
        out = subprocess.run(["mpc", *args], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return "(mpc no responde)", "", ""
    lines = [l for l in out.splitlines() if l.strip()]
    song = state = vol = ""
    for l in lines:
        if l.startswith("["):
            state = l.split("]")[0] + "]"
        elif l.startswith("volume:"):
            vol = l.split()[1]
        else:
            song = l
    return song, state or "[stopped]", vol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--margin", type=float, default=0.4)
    ap.add_argument("--threshold", type=float, default=15, help="umbral de confianza general")
    ap.add_argument("--thr", nargs="*", default=[], help="umbrales por gesto, p. ej. like=8 one=12")
    ap.add_argument("--frames", type=int, default=5, help="cuadros seguidos con el mismo gesto")
    ap.add_argument("--cooldown", type=float, default=1.0, help="segundos de pausa tras un comando")
    ap.add_argument("--threads", type=int, default=1, help="hilos de la CNN (MediaPipe usa el resto)")
    ap.add_argument("--dry-run", action="store_true", help="no mandar comandos a MPD")
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    args = ap.parse_args()

    thr = {g: args.threshold for g in ACTIONS}
    for item in args.thr:
        g, v = item.split("=")
        assert g in ACTIONS, f"gesto desconocido: {g}"
        thr[g] = float(v)
    print("umbrales:", thr)

    cnn = CNNPipeline(HERE / "models" / "gesture_cnn.onnx", threads=args.threads)
    landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(HERE / "models" / "hand_landmarker.task")),
        running_mode=vision.RunningMode.VIDEO, num_hands=1))

    cam = Picamera2()
    cam.configure(cam.create_preview_configuration(
        main={"size": (args.width, args.height), "format": "RGB888"}))   # bytes B, G, R
    cam.start()

    win = "Demo gestos -> musica"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, args.width * 3 // 2, args.height * 3 // 2)

    rotate, dry = args.rotate, args.dry_run
    t0_global = time.monotonic()
    t_prev, fps = t0_global, 0.0
    cand, streak = None, 0            # gesto candidato y cuántos cuadros seguidos lleva
    armed = {g: True for g in ACTIONS}  # palm/fist/peace/one: se rearman al soltar el gesto
    away = {g: 0 for g in ACTIONS}      # cuadros seguidos sin ese gesto (para rearmar sin parpadeos)
    t_last_cmd = -1e9
    last_cmd_txt, t_last_txt = "", -1e9
    song, state, vol = mpc()
    t_status = time.monotonic()

    while True:
        bgr = cam.capture_array()
        if rotate:
            bgr = cv2.rotate(bgr, cv2.ROTATE_180)
        bgr = np.ascontiguousarray(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        now = time.monotonic()

        t0 = time.perf_counter()
        res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                                          int((now - t0_global) * 1000))
        mp_ms = (time.perf_counter() - t0) * 1000

        view = bgr.copy()
        pred, conf, cnn_ms, crop = None, 0.0, 0.0, None
        if res.hand_landmarks:
            lm = res.hand_landmarks[0]
            pts = [(int(p.x * w), int(p.y * h)) for p in lm]
            for chain in FINGERS:
                for a, b in zip(chain, chain[1:]):
                    cv2.line(view, pts[a], pts[b], (255, 255, 255), 2)
            box = hand_box(lm, w, h)
            x0, y0, x1, y1 = square_crop(box, w, h, args.margin)
            # la CNN recibe el recorte RGB 128×128 uint8, igual que en el entrenamiento
            crop = cv2.resize(rgb[y0:y1, x0:x1], (128, 128), interpolation=cv2.INTER_LINEAR)
            t0 = time.perf_counter()
            k, conf = confidence(cnn.scores(crop))
            cnn_ms = (time.perf_counter() - t0) * 1000
            pred = CLASSES[k]
            cv2.rectangle(view, (x0, y0), (x1, y1), (0, 0, 255), 2)

        # --- lógica de comandos ---
        sure = pred in ACTIONS and conf >= thr[pred]
        if sure and pred == cand:
            streak += 1
        elif sure:
            cand, streak = pred, 1
        else:
            cand, streak = None, 0
        for g in ACTIONS:                 # soltar el gesto N cuadros seguidos lo rearma
            away[g] = 0 if g == cand else away[g] + 1
            if away[g] >= args.frames:
                armed[g] = True
        if cand and streak >= args.frames and armed[cand] and now - t_last_cmd >= args.cooldown:
            cmd, label, repeat = ACTIONS[cand]
            if not dry:
                song, state, vol = mpc(*cmd)
                t_status = now
            last_cmd_txt, t_last_txt = (label + ("  (prueba)" if dry else "")), now
            print(f"{time.strftime('%H:%M:%S')}  {cand:8s} conf {conf:5.1f}  -> {label}"
                  + ("  [prueba, no enviado]" if dry else ""))
            t_last_cmd = now
            streak = 0
            if not repeat:
                armed[cand] = False
        if now - t_status > 2:            # refrescar estado de MPD de vez en cuando
            song, state, vol = mpc()
            t_status = now

        # --- dibujo (en espejo, como un espejo normal) ---
        disp = cv2.flip(view, 1)
        if crop is not None:
            disp[h - 136:h - 8, w - 136:w - 8] = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.rectangle(disp, (w - 136, h - 136), (w - 8, h - 8), (0, 0, 255), 1)
        disp[:110] = (disp[:110] * 0.35).astype(np.uint8)

        if pred is None:
            text(disp, "Sin mano", (12, 32), 0.9, (160, 160, 160))
        else:
            col = (0, 220, 0) if sure else (0, 200, 255) if pred in ACTIONS else (160, 160, 160)
            act = ACTIONS[pred][1] if pred in ACTIONS else "nada"
            text(disp, f"{pred.upper()}  ({act})", (12, 32), 0.9, col)
            # barra de confianza con la marca del umbral
            bx, by, bw = 12, 45, 300
            t_g = thr.get(pred, args.threshold)
            cv2.rectangle(disp, (bx, by), (bx + bw, by + 14), (80, 80, 80), -1)
            cv2.rectangle(disp, (bx, by), (bx + int(bw * min(conf, 40) / 40), by + 14), col, -1)
            tx = bx + int(bw * min(t_g, 40) / 40)
            cv2.line(disp, (tx, by - 4), (tx, by + 18), (255, 255, 255), 2)
            text(disp, f"confianza {conf:4.1f} / umbral {t_g:.0f}", (bx + bw + 12, by + 13), 0.5)
            if cand:
                ready = armed[cand] and now - t_last_cmd >= args.cooldown
                msg = (f"mantener: {min(streak, args.frames)}/{args.frames}" if ready
                       else "baja la mano o cambia de gesto" if not armed[cand] else "pausa...")
                text(disp, msg, (bx, 82), 0.55, (0, 255, 255))
        text(disp, ascii_(f"{state} {song}")[:60], (12, 104), 0.5, (200, 200, 200), 1)

        if now - t_last_txt < 1.5:        # aviso grande del último comando
            text(disp, last_cmd_txt, (w // 2 - 15 * len(last_cmd_txt) // 2, h // 2), 1.2, (0, 255, 0), 3)

        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        text(disp, f"vol {vol}  |  {fps:4.1f} fps  |  MediaPipe {mp_ms:4.1f} ms  CNN {cnn_ms:4.1f} ms"
                   + ("  |  MODO PRUEBA (d)" if dry else ""), (12, h - 12), 0.5)

        cv2.imshow(win, disp)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("t"):
            rotate = not rotate
        elif key == ord("d"):
            dry = not dry
            print("modo prueba:", dry)
        elif key == ord("s"):
            d = HERE / "results" / "demo"
            d.mkdir(parents=True, exist_ok=True)
            name = d / f"snap_{time.strftime('%H%M%S')}.jpg"
            cv2.imwrite(str(name), disp)
            print("guardado:", name)

    cam.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
