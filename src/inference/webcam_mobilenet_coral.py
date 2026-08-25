import cv2
import time
import numpy as np

from pycoral.adapters import common
from pycoral.adapters import classify
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter


MODEL = "models/mobilenet_bird_edgetpu.tflite"
LABELS = "models/inat_bird_labels.txt"


# -----------------------------
# Load Edge TPU model
# -----------------------------

interpreter = make_interpreter(MODEL)
interpreter.allocate_tensors()

labels = read_label_file(LABELS)

w, h = common.input_size(interpreter)

print("Model input size:", w, "x", h)


# -----------------------------
# Get quantization parameters
# -----------------------------

params = common.input_details(
    interpreter,
    "quantization_parameters"
)

scale = params["scales"][0]
zero = params["zero_points"][0]

mean = 128.0
std = 128.0


# -----------------------------
# Open laptop webcam
# -----------------------------

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Could not open webcam")
    exit()


print("Camera opened successfully")
print("Press q to quit")


# -----------------------------
# Live inference loop
# -----------------------------

while True:

    ok, frame = cap.read()

    if not ok:
        print("Could not read webcam frame")
        break


    # Keep original frame for displaying
    display = frame.copy()


    # -------------------------
    # Convert BGR -> RGB
    # -------------------------

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )


    # -------------------------
    # Resize to model input
    # -------------------------

    rgb = cv2.resize(
        rgb,
        (w, h)
    )


    # -------------------------
    # Quantization / preprocessing
    # -------------------------

    if (
        abs(scale * std - 1) < 1e-5
        and
        abs(mean - zero) < 1e-5
    ):

        x = rgb.astype(np.uint8)

    else:

        x = (
            rgb.astype(np.float32) - mean
        ) / (std * scale) + zero

        x = np.clip(
            x,
            0,
            255
        )

        x = x.astype(np.uint8)


    # -------------------------
    # Put frame into model
    # -------------------------

    common.set_input(
        interpreter,
        x
    )


    # -------------------------
    # Coral inference
    # -------------------------

    start = time.perf_counter()

    interpreter.invoke()

    latency = (
        time.perf_counter() - start
    ) * 1000


    # -------------------------
    # Get top prediction
    # -------------------------

    classes = classify.get_classes(
        interpreter,
        top_k=1
    )


    # -------------------------
    # Confidence threshold
    # -------------------------

    if classes:

        c = classes[0]

        label = labels.get(
            c.id,
            str(c.id)
        )

        score = c.score


        if score < 0.50:

            text = (
                f"No confident bird | "
                f"{score:.2f} | "
                f"{latency:.1f} ms"
            )

        else:

            text = (
                f"{label} | "
                f"{score:.2f} | "
                f"{latency:.1f} ms"
            )

    else:

        text = (
            f"No prediction | "
            f"{latency:.1f} ms"
        )


    # -------------------------
    # Draw prediction
    # -------------------------

    cv2.putText(
        display,
        text,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )


    # -------------------------
    # Display webcam
    # -------------------------

    cv2.imshow(
        "MobileNet + Coral USB",
        display
    )


    # -------------------------
    # Press q to exit
    # -------------------------

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# -----------------------------
# Cleanup
# -----------------------------

cap.release()

cv2.destroyAllWindows()