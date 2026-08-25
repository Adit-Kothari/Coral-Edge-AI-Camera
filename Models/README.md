# Models

Place the required model files here.

## MobileNet

Expected paths:

```text
models/mobilenet_bird_edgetpu.tflite
models/inat_bird_labels.txt
```

## DeiT

Expected paths:

```text
models/deit_coral/TPU_spatial_extractor.tflite
models/deit_coral/TPU_temporal_extractor.tflite
```

## YOLOS

The YOLOS script loads:

```text
hustvl/yolos-tiny
```

through Hugging Face Transformers rather than from a local model file.

Large binary model files are ignored by `.gitignore` by default.
