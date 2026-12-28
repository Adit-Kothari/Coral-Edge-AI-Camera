# coral-edge-ai-camera

A Windows Edge AI project using the **Google Coral USB Accelerator**, USB camera input, OpenCV, PyCoral/TensorFlow Lite, MobileNet, DeiT temporal inference, and a YOLOS-Tiny comparison baseline.

## Project overview

The project started with Coral hardware/software setup and progressed to camera capture and multiple inference experiments.

```text
                 USB Camera
                     │
                     ▼
                  OpenCV
                     │
          ┌──────────┴──────────┐
          │                     │
          ▼                     ▼
   Edge-TPU models          YOLOS-Tiny
          │                 CPU / CUDA
          ▼                     │
   Coral USB Accelerator        │
          │                     │
          └──────────┬──────────┘
                     ▼
              Predictions
                     │
              Logs / Images
```

## Repository structure

```text
coral-edge-ai-camera/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── docs/
│   ├── setup-guide.md
│   ├── hardware-setup.md
│   ├── experiments.md
│   └── troubleshooting.md
│
├── src/
│   ├── tests/
│   │   ├── test_camera.py
│   │   └── test_deit_coral.py
│   │
│   └── inference/
│       ├── webcam_deit_coral.py
│       ├── webcam_mobilenet_coral.py
│       ├── mobilenet_coral_image.py
│       └── webcam_yolos.py
│
├── models/
│   └── README.md
│
├── test_images/
│   └── README.md
│
└── results/
    ├── README.md
    └── inference logs
```

## Experiments included

### Camera validation

`src/tests/test_camera.py`

Tests webcam capture using OpenCV.

### DeiT + Coral

`src/tests/test_deit_coral.py` verifies the spatial and temporal model interfaces.

`src/inference/webcam_deit_coral.py` performs the full temporal pipeline:

```text
Webcam
  ↓
Spatial feature extraction
  ↓
16-frame feature sequence
  ↓
Temporal model
  ↓
Violence / Normal
  ↓
CSV + annotated images
```

The supplied implementation records timestamp, clip ID, prediction, scores, latency, and image path.

### MobileNet + Coral

`src/inference/webcam_mobilenet_coral.py`

Runs live bird classification using an Edge-TPU-compiled MobileNet model.

### MobileNet image benchmark

`src/inference/mobilenet_coral_image.py`

Runs a fixed image through the Coral model repeatedly and reports top-3 predictions and timing.

### YOLOS-Tiny baseline

`src/inference/webcam_yolos.py`

Runs `hustvl/yolos-tiny` through Hugging Face Transformers. It selects CUDA when available and otherwise CPU, detects people, draws boxes, and records latency/FPS.

This is a **comparison baseline**, not an Edge TPU model.

## Installation

Use the dedicated Coral environment:

```bat
py -3.9 -m venv coral-env
coral-env\Scripts\activate
```

Install the Coral stack:

```bat
python -m pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0
python -m pip install numpy==1.23.5
python -m pip install opencv-python==4.8.1.78 --no-deps
```

The Windows Edge TPU runtime must also be installed.

See [`docs/setup-guide.md`](docs/setup-guide.md).

## Running

Camera test:

```bat
python src/tests/test_camera.py
```

Then use the inference scripts after placing their required model files in `models/`.

## Models

The repository contains the **model path/documentation**, but model binaries are not committed by default.

Expected files include:

```text
models/
├── mobilenet_bird_edgetpu.tflite
├── inat_bird_labels.txt
└── deit_coral/
    ├── TPU_spatial_extractor.tflite
    └── TPU_temporal_extractor.tflite
```

YOLOS-Tiny is downloaded by Transformers:

```text
hustvl/yolos-tiny
```

See [`models/README.md`](models/README.md).

## Results

Measured on 20 Aug 2026 on a Windows laptop with a Coral USB Accelerator. The raw logs are in `results/`.

| Model | Runs on | Log file | Samples | Mean latency | Range |
|---|---|---|---|---|---|
| DeiT spatial extractor | Edge TPU | `inference_log_deit.csv` | 16 clips | 59.4 ms per frame | 58.1-60.2 ms |
| DeiT temporal model | Edge TPU | `inference_log_deit.csv` | 16 clips | 27.3 ms per clip | 21.7-35.9 ms |
| DeiT, whole 16-frame clip | Edge TPU | `inference_log_deit.csv` | 16 clips | 977 ms per clip | 952-997 ms |
| YOLOS-Tiny | CPU | `inference_log_yolos.csv` | 5 frames | 370 ms per frame (2.7 FPS) | 322-444 ms |

Accuracy was not measured: the webcam clips have no ground-truth labels.

## Environment separation

General Scikit-Learn development was kept separate from the Coral environment.

```text
Python 3.13
└── Scikit-Learn 1.9.0

Python 3.9 / coral-env
├── PyCoral
├── TensorFlow Lite Runtime
├── NumPy 1.23.5
├── OpenCV 4.8.1
└── Coral USB Accelerator
```

## Project status

**Hardware:** Coral USB Accelerator detected  
**Camera:** Live capture working  
**Coral MobileNet inference:** Included  
**Coral DeiT inference:** Included  
**YOLOS comparison:** Included  
**Result logging:** Included  

## Documentation

- [Setup Guide](docs/setup-guide.md)
- [Hardware Setup](docs/hardware-setup.md)
- [Experiments](docs/experiments.md)
- [Troubleshooting](docs/troubleshooting.md)
