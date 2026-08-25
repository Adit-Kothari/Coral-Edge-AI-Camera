import time
from PIL import Image

from pycoral.adapters import common
from pycoral.adapters import classify
from pycoral.utils.dataset import read_label_file
from pycoral.utils.edgetpu import make_interpreter


MODEL = "models/mobilenet_bird_edgetpu.tflite"
IMAGE = "test_images/parrot.jpg"
LABELS = "models/inat_bird_labels.txt"


# Load labels
labels = read_label_file(LABELS)


# Load MobileNet onto Coral
interpreter = make_interpreter(MODEL)
interpreter.allocate_tensors()


# Find required model input size
w, h = common.input_size(interpreter)

print("Model input size:", w, "x", h)


# Load test image
image = Image.open(IMAGE).convert("RGB")

# Resize to MobileNet input size
image = image.resize((w, h))


# Put image into input tensor
common.set_input(interpreter, image)


# First inference = warm-up / model loading
interpreter.invoke()


# Run multiple times for useful timing
times = []

for i in range(10):

    start = time.perf_counter()

    interpreter.invoke()

    latency = (time.perf_counter() - start) * 1000

    times.append(latency)

    print(f"Run {i + 1}: {latency:.2f} ms")


# Get top 3 predictions
classes = classify.get_classes(
    interpreter,
    top_k=3
)


print("\n--- RESULTS ---")

for c in classes:

    label = labels.get(c.id, str(c.id))

    print(
        f"{label}: {c.score:.4f}"
    )


print("\n--- CORAL PERFORMANCE ---")

print(
    f"Average: {sum(times) / len(times):.2f} ms"
)

print(
    f"Minimum: {min(times):.2f} ms"
)