# Hardware Setup

## Hardware

- Windows 64-bit PC
- Google Coral USB Accelerator
- USB webcam

The webcam and Coral Accelerator are connected separately to the PC.

## Data flow

```text
USB Camera
    ↓
OpenCV
    ↓
Preprocessing
    ↓
Inference model
    ↓
Coral USB Accelerator (for Edge TPU models)
    ↓
Prediction
    ↓
Display / CSV / saved image
```

The camera test is deliberately kept separate from inference so hardware/camera problems can be diagnosed independently.
