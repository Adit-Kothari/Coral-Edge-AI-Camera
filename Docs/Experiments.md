# Experiment Summary

## Camera
`test_camera.py` opens camera index 0, checks frame reads, displays the webcam, and exits on `q`. fileciteturn0file0L3-L23

## DeiT
`test_deit_coral.py` loads the spatial and temporal Edge TPU models and prints their tensor shapes, dtypes, and quantization parameters. fileciteturn0file1L3-L33

`webcam_deit_coral.py` processes webcam frames, extracts spatial features, groups 16 frames, runs the temporal model, classifies violence/normal, and records timing/results. fileciteturn0file2L151-L190 fileciteturn0file2L469-L659

## MobileNet
`webcam_mobilenet_coral.py` performs live bird classification with an Edge TPU MobileNet model. fileciteturn0file3L45-L61 fileciteturn0file3L134-L191

`mobilenet_coral_image.py` benchmarks 10 Coral inference runs on a test image and reports top-3 classes and timing. fileciteturn0file5L30-L63

## YOLOS
`webcam_yolos.py` uses YOLOS-Tiny through Transformers, running on CUDA when available or CPU otherwise, and detects people with bounding boxes. fileciteturn0file4L60-L84 fileciteturn0file4L223-L297
