# Gesture Music Control: a Compact CNN versus HOG + SVM on a Raspberry Pi 5

Course project for **ICOM6015 – Neural Networks and Deep Learning** (University of Puerto Rico at
Mayagüez, Fall 2026).

The project asks whether, for touch-free music control, it is worth letting a convolutional neural
network learn its own image features, or whether hand-crafted features with a classical classifier
are enough. Both classifiers receive the same input: a 128×128 RGB crop of one hand. They output
scores for seven classes: `palm`, `fist`, `like`, `dislike`, `peace`, `one`, and `no_gesture` (a
relaxed hand). The models are trained on HaGRIDv2 and deployed on a Raspberry Pi 5, where a live
demo maps gestures to music-player commands.

| | HOG + linear SVM | MobileNetV3-Small (3 seeds) |
|---|---|---|
| Test balanced accuracy (1,399 unseen subjects) | 95.82% | 99.86–99.87% |
| Commands recognized at ≤ 1% false activations | 24.97% | ≈ 48.96% |
| Median latency on Raspberry Pi 5, 1 thread / 4 threads | 1.51 / 1.51 ms | 5.47 / 2.88 ms |

The CNN improves balanced accuracy by **+4.05 pp** (95% subject-bootstrap CI [3.73, 4.38]) and
meets the predeclared latency budget of 50 ms. Full details are in the report.

## Quick start (5 minutes, any CPU)

Runs both trained models on 500 HaGRIDv2 validation crops included in the Release. It needs no
dataset, GPU, camera, or Raspberry Pi; the models are downloaded automatically.

```bash
git clone https://github.com/dmerchan01/gesture-music-control.git
cd gesture-music-control
python3 -m venv .venv && source .venv/bin/activate
pip install -r pi/requirements-pi.txt matplotlib
python quick_start.py --save examples.png
```

It prints the accuracy of each model, the time per crop, and a check that the scores match those
computed on the training PC. With `--save`, it also writes a grid of crops with both predictions.
Expected output: CNN 99.8% (1 error in 500), HOG + SVM 96.0% (20 errors), and 100% the same
predictions as the PC for both. These are validation crops; the report's test results come from
the full test split (section 3).

## Repository layout

| Path | Contents |
|---|---|
| `hagrid.py` | Dataset paths, classes, annotation loading, hand cropping |
| `precompute_crops.py` | Writes the 128×128 crops and `manifest.csv` |
| `hog_features.py`, `train_svm.py` | O1: HOG features and the final linear SVM |
| `cnn_data.py`, `train_cnn.py` | O2: data pipeline, augmentations, and MobileNetV3-Small training |
| `predict.py` | Scores of both models on a split (test only with `--test`) |
| `export_models.py` | Exports both models for the Pi and checks that the outputs match |
| `quick_start.py` | Runs both trained models on 500 sample crops on any CPU (see Quick start) |
| `01`–`06_*.ipynb` | Data exploration, SVM selection, CNN analysis, thresholds, test evaluation, brightness analysis |
| `figures/` | Figures produced by the notebooks |
| `pi/` | Raspberry Pi code: inference pipelines, latency benchmark, MediaPipe tests, live demo |
| `pi/results/` | Latency results and the summaries of the live MediaPipe check |

Code comments and notebook cells are in Spanish; the markdown in the notebooks is in English.

## 1. Setup (training PC)

Tested on Linux with Python 3.14.10 and an AMD Radeon RX 9070 XT (ROCm 10.0). Training used fp32
throughout.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/rocm10.0
pip install -r requirements.txt
```

For an NVIDIA GPU or a CPU-only machine, install the matching `torch`/`torchvision` build from
<https://pytorch.org> instead of the ROCm one.

## 2. Data: HaGRIDv2

Download the 512-pixel release (one zip of about 119 GB) and the annotations from the
[HaGRID repository](https://github.com/hukenovs/hagrid). Extract them to `~/Dataset/hagridv2/`, or
edit `DATA_DIR` in `hagrid.py`:

```text
~/Dataset/hagridv2/
├── annotations/{train,val,test}/<gesture>.json
└── HaGRIDv2_dataset_512/<gesture>/*.jpg
```

Only these folders are needed: `palm`, `fist`, `like`, `dislike`, `peace`, `one`, `no_gesture`, and,
for the false-activation analysis, `ok`, `call`, `three`.

## 3. Reproducing the experiment

Run the steps in this order. Test data is touched only in step 8.

```bash
# 1. Explore the data and check that the subject split is disjoint
jupyter lab 01_data_exploration.ipynb

# 2. Hand crops for the 7 classes, plus the unused gestures for false activations
python precompute_crops.py
python precompute_crops.py --folders ok call three --splits val test --out data/crops_unused

# 3. O1: HOG features, C sweep on validation (notebook 02), final SVM
python hog_features.py
jupyter lab 02_hog_svm.ipynb
python train_svm.py

# 4. O2: CNN configurations (seed 0), then 3 seeds of the chosen one
python train_cnn.py --name pilot --epochs 2
python train_cnn.py --name lr1e-3_ds --lr 1e-3 --epochs 10
python train_cnn.py --name lr1e-3_nods --lr 1e-3 --no-downscale --epochs 10
python train_cnn.py --name lr3e-4_ds --lr 3e-4 --epochs 10
python train_cnn.py --name scratch_ds --scratch --lr 3e-3 --epochs 10
python train_cnn.py --name lr1e-3_ds_s1 --lr 1e-3 --epochs 10 --seed 1   # and _s2 --seed 2,
python train_cnn.py --name lr1e-3_nods_s1 --lr 1e-3 --no-downscale --epochs 10 --seed 1   # likewise

# 5. Validation analysis of the CNN runs
jupyter lab 03_cnn_analysis.ipynb

# 6. Validation scores, then confidence thresholds and false activations
python predict.py --crops data/crops --split val
python predict.py --crops data/crops_unused --split val
jupyter lab 04_thresholds.ipynb

# 7. Export both models for the Pi (checks equivalence with PyTorch/scikit-learn)
python export_models.py

# 8. O3: single test evaluation, then the brightness analysis
python predict.py --crops data/crops --split test --test
python predict.py --crops data/crops_unused --split test --test
jupyter lab 05_test_evaluation.ipynb 06_brightness.ipynb
```

Seeds: CNN 0, 1, 2; the SVM and the bootstrap use 0.

## 4. Trained models

The two trained models, plus two supporting files, are attached to the
[GitHub Release](https://github.com/dmerchan01/gesture-music-control/releases/tag/v1.0):

| File | Contents |
|---|---|
| `gesture_cnn.onnx` | MobileNetV3-Small (seed 0), fp32, ImageNet normalization inside the graph; input `uint8 (1, 128, 128, 3)` |
| `hog_svm.npz` | StandardScaler and linear SVM as arrays (mean, scale, coef, intercept) plus the HOG parameters |
| `samples.npz` | Not a model: 500 validation crops with the PC's reference predictions, used to check the Pi |
| `hand_landmarker.task` | Not trained here: MediaPipe's hand landmarker, used by the demo |

Place them in `pi/models/`.

## 5. Raspberry Pi 5: latency and live demo

See [`pi/README.md`](pi/README.md).

## License and attribution

- **Code:** MIT (see `LICENSE`).
- **Data and trained models:** the models are trained on **HaGRIDv2**, released under
  [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) by its authors. The model files and
  `samples.npz` (which contains HaGRIDv2 crops) are shared under the same license.
- **MobileNetV3-Small** weights are initialized from torchvision's ImageNet checkpoint.

If you use this work, please also cite the dataset:

> A. Nuzhdin, A. Nagaev, A. Sautin, A. Kapitanov, and K. Kvanchiani, "HaGRIDv2: 1M images for static
> and dynamic hand gesture recognition," arXiv:2412.01508, 2024.
