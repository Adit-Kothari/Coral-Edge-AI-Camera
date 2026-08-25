# Setup Guide

## 1. Coral environment

The validated Coral environment uses Python 3.9.1.

```bat
py -3.9 -m venv coral-env
coral-env\Scripts\activate
```

## 2. PyCoral

```bat
python -m pip install --extra-index-url https://google-coral.github.io/py-repo/ pycoral~=2.0
```

## 3. Edge TPU runtime

The Windows runtime used during setup came from:

```text
D:\Python\edgetpu_runtime_20221024.zip
```

After extraction, the installer was located at:

```text
D:\Python\edgetpu_runtime\edgetpu_runtime\install.bat
```

## 4. NumPy compatibility

The working PyCoral environment uses NumPy 1.23.5:

```bat
python -m pip uninstall numpy -y
python -m pip install numpy==1.23.5
```

## 5. OpenCV

The tested OpenCV version was installed without allowing it to change NumPy:

```bat
python -m pip install opencv-python==4.8.1.78 --no-deps
```

## 6. Verify Coral

```bat
python -c "from pycoral.utils.edgetpu import list_edge_tpus; print(list_edge_tpus())"
```

A successful setup previously returned:

```text
[{'type': 'usb', 'path': '/sys/bus/usb/devices/1-15'}]
```

## 7. Verify camera

```bat
python src/tests/test_camera.py
```

Press `Q` to stop the live camera.

## 8. Run inference

Use the scripts in `src/inference/` after placing the required model files in the paths documented in `models/README.md`.
