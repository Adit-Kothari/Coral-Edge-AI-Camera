# Experiment Summary

## Camera
`test_camera.py` opens camera index 0, checks frame reads, displays the webcam, and exits on `q`.

## DeiT
`test_deit_coral.py` loads the spatial and temporal Edge TPU models and prints their tensor shapes, dtypes, and quantization parameters.

`webcam_deit_coral.py` processes webcam frames, extracts spatial features, groups 16 frames, runs the temporal model, classifies violence/normal, and records timing/results.

## MobileNet
`webcam_mobilenet_coral.py` performs live bird classification with an Edge TPU MobileNet model.

`mobilenet_coral_image.py` benchmarks 10 Coral inference runs on a test image and reports top-3 classes and timing.

## YOLOS
`webcam_yolos.py` uses YOLOS-Tiny through Transformers, running on CUDA when available or CPU otherwise, and detects people with bounding boxes.
