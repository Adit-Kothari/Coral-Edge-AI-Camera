# Troubleshooting

## PyCoral `_ARRAY_API not found`

This occurred when NumPy 2.x was used with the native PyCoral extension.

Use:

```bat
python -m pip install numpy==1.23.5
```

## Edge TPU DLL error

If PyCoral cannot load the Edge TPU runtime, install the Windows Edge TPU runtime and restart Windows.

## `cv2` not found

Make sure the script is running inside `coral-env`:

```bat
coral-env\Scripts\activate
python -c "import cv2; print(cv2.__version__)"
```

## IDLE uses the wrong Python

Check:

```python
import sys
print(sys.executable)
```

For Coral scripts it should point to:

```text
C:\Users\DELL\coral-env\Scripts\python.exe
```

Launch IDLE from the environment if required:

```bat
python -m idlelib
```

## Model files missing

The scripts expect model files at specific paths. See `models/README.md`.

Model binaries are not automatically included because they can be large and may have separate licensing/distribution requirements.
