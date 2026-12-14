# Raspberry Pi 5: latency benchmark and live demo

Inference only: no PyTorch or scikit-learn on the Pi. Tested on a Raspberry Pi 5 Model B (8 GB,
4× Cortex-A76 @ 2.4 GHz) running Debian 13 (trixie) aarch64 and Python 3.13.5, with the Raspberry Pi
AI Camera (Sony IMX500, used as a normal camera) and a Bluetooth speaker.

| File | Purpose |
|---|---|
| `pipelines.py` | Both inference pipelines: 128×128 RGB uint8 crop → 7 scores (all preprocessing included) |
| `bench_latency.py` | Latency protocol: equivalence check against the PC, then 20 warm-up and 500 timed calls |
| `mp_camera_test.py` | Camera + MediaPipe check without a window (detection rate, MediaPipe latency) |
| `camera_preview.py` | Live preview with landmarks, crop, and a sharpness meter, used to focus the lens |
| `mp_guided_test.py` | Guided per-gesture recording of MediaPipe crops (informal live check) |
| `eval_mp_crops.py` | Runs both models on the recorded crops and writes `results/mp_test/eval_crops.csv` |
| `demo.py` | Live demo: camera → MediaPipe → crop → CNN → `mpc` command |

## 1. Environment

`python3-picamera2` comes preinstalled on Raspberry Pi OS (version 0.3.37 was used); the IMX500
firmware package `imx500-all` is **not** needed to use the AI Camera as a normal camera.

```bash
sudo apt install mpd mpc
python3 -m venv --system-site-packages .venv     # system packages give access to picamera2
.venv/bin/pip install -r requirements-pi.txt     # enough for the latency benchmark
.venv/bin/pip install mediapipe==1.3.0 opencv-contrib-python==5.1.0.95   # camera scripts and demo
```

Exact versions of every package in the venv are in `requirements-pi-lock.txt`. Run the scripts with
`.venv/bin/python` (the system Python lacks `cv2`). MediaPipe 1.3.0 no longer ships the legacy
`mp.solutions` API; the scripts use the Tasks API (`HandLandmarker`).

Place the models from the GitHub Release in `models/`: `gesture_cnn.onnx`, `hog_svm.npz`,
`samples.npz`. Also add MediaPipe's hand landmarker model:

```bash
wget -O models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The URL points to `latest`, so it may serve a newer model in the future. The exact file we used
(7,819,105 bytes, downloaded on 2026-12-06) is also attached to the Release, with SHA-256
`fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1`.

## 2. Latency benchmark (O3)

Run it with nothing heavy in the background (ideally over SSH), with a heatsink or fan, and check
`vcgencmd get_throttled` (it should be `0x0`).

```bash
.venv/bin/python bench_latency.py --threads 1
sleep 60
.venv/bin/python bench_latency.py --threads 4
```

First the script checks that the Pi reproduces the PC's predictions on the 500 samples, and it stops
if they differ. Then it writes `results/latency_<host>_t<threads>.json` with the median, p95,
temperature, throttling flags, and clock frequency. Our results are in `results/`.

## 3. Music player (MPD)

MPD runs as a **user** service and plays local files through PipeWire on a Bluetooth speaker. The
Pi 5 has audio only over HDMI, so the speaker is needed.

```bash
sudo systemctl disable --now mpd.service mpd.socket      # the system-wide instance is not used
mkdir -p ~/.config/mpd/playlists ~/.local/state/mpd
cp mpd.conf.example ~/.config/mpd/mpd.conf               # edit music_directory if needed
systemctl --user enable --now mpd
mpc update
```

Pair the speaker once with `bluetoothctl` (`scan on`, then `pair`, `trust`, and `connect` with its
address). Put your own music in the folder set by `music_directory`; no music is included in this
repository. The template uses MPD's software mixer, because PipeWire's mixer lost the volume while
playback was stopped.

## 4. Camera and live demo

The AI Camera has a **manual-focus** lens: remove the protective cover and turn the lens ring while
`camera_preview.py` shows the sharpness meter.

```bash
.venv/bin/python camera_preview.py         # focus the lens by hand (q to quit)
.venv/bin/python demo.py --dry-run         # shows the recognized commands without sending them
.venv/bin/python demo.py                   # the tested configuration: all defaults
```

The defaults are `--margin 0.4 --threshold 15 --frames 5 --cooldown 1.0 --threads 1` at 640×480.
`like` reaches the threshold less often than the other gestures; `--thr like=8` lowers its threshold
(not tuned). The `d` key toggles dry-run mode while the demo runs.

| Gesture | Action | Command |
|---|---|---|
| `palm` | toggle play/pause | `mpc toggle` |
| `fist` | stop | `mpc stop` |
| `like` / `dislike` | volume +10 / −10 | `mpc volume ±10` |
| `peace` / `one` | next / previous track | `mpc next` / `mpc prev` |
| `no_gesture` | nothing | — |

A command runs only if the CNN's confidence (top-1 minus top-2 logit) is at least the threshold
(`--threshold`, 15 by default; per-gesture values with `--thr like=8`). The same gesture must also
hold for `--frames` consecutive frames (5 by default), and there is a pause of `--cooldown` seconds
after each command (1 s). The demo crops with a 40% margin (`--margin 0.4`) because MediaPipe's
landmark box is tighter than HaGRID's boxes. The demo illustrates the use of the classifier; it is
not part of the evaluated experiment.
