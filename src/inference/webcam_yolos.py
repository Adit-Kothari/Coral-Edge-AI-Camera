import cv2
import csv
import os
import time
import torch

from datetime import datetime
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForObjectDetection


# ============================================================
# CONFIGURATION
# ============================================================

MODEL = "hustvl/yolos-tiny"

# Save one result every N frames
SAVE_EVERY = 30

# Minimum confidence required for detection
THRESHOLD = 0.65


# ============================================================
# CREATE RESULT FOLDERS
# ============================================================

os.makedirs("results", exist_ok=True)
os.makedirs("results/images", exist_ok=True)


# ============================================================
# CREATE CSV FILE
# ============================================================

csv_path = "results/inference_log.csv"

csv_file = open(
    csv_path,
    "w",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(csv_file)

writer.writerow([
    "timestamp",
    "frame_id",
    "prediction",
    "confidence",
    "people_detected",
    "latency_ms",
    "fps",
    "image_path"
])


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Running on:", device)


# ============================================================
# LOAD YOLOS-TINY
# ============================================================

print("Loading YOLOS-Tiny...")

processor = AutoImageProcessor.from_pretrained(MODEL)

model = AutoModelForObjectDetection.from_pretrained(MODEL)

model.to(device)
model.eval()

print("Model loaded successfully.")


# ============================================================
# OPEN WEBCAM
# ============================================================

cap = cv2.VideoCapture(0)

cap.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640
)

cap.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480
)

if not cap.isOpened():

    print("Could not open webcam.")

    csv_file.close()

    exit()


print("Webcam opened.")
print("Press 'q' to stop.")
print()


# ============================================================
# STATISTICS
# ============================================================

frame_id = 0

latencies = []

start_program = time.perf_counter()


# ============================================================
# MAIN CAMERA LOOP
# ============================================================

while True:

    ok, frame = cap.read()

    if not ok:

        print("Could not read webcam frame.")

        break


    frame_id += 1


    # ========================================================
    # CAMERA IMAGE
    # ========================================================

    # OpenCV gives BGR
    # neural network expects RGB

    rgb = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    image = Image.fromarray(rgb)


    # ========================================================
    # PREPROCESS IMAGE
    # ========================================================

    inputs = processor(
        images=image,
        return_tensors="pt"
    )

    inputs = {
        k: v.to(device)
        for k, v in inputs.items()
    }


    # ========================================================
    # YOLOS INFERENCE
    # ========================================================

    t0 = time.perf_counter()

    with torch.no_grad():

        outputs = model(**inputs)

    latency = (
        time.perf_counter() - t0
    ) * 1000


    latencies.append(latency)


    # Model FPS based only on inference time

    if latency > 0:

        fps = 1000.0 / latency

    else:

        fps = 0


    # ========================================================
    # POST PROCESS MODEL OUTPUT
    # ========================================================

    h, w = frame.shape[:2]

    target_sizes = torch.tensor(
        [[h, w]],
        device=device
    )

    results = processor.post_process_object_detection(
        outputs,
        threshold=THRESHOLD,
        target_sizes=target_sizes
    )[0]


    # ========================================================
    # FIND PEOPLE
    # ========================================================

    people = 0

    best_confidence = 0.0


    for score, label, box in zip(
        results["scores"],
        results["labels"],
        results["boxes"]
    ):

        class_name = model.config.id2label[
            label.item()
        ]


        # We only want humans
        if class_name != "person":

            continue


        people += 1

        confidence = score.item()


        if confidence > best_confidence:

            best_confidence = confidence


        # ====================================================
        # BOUNDING BOX
        # ====================================================

        x1, y1, x2, y2 = box.tolist()

        x1 = int(x1)
        y1 = int(y1)
        x2 = int(x2)
        y2 = int(y2)


        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )


        # ====================================================
        # LABEL ON PERSON
        # ====================================================

        text = f"Person {confidence:.2f}"

        cv2.putText(
            frame,
            text,
            (x1, max(y1 - 10, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )


    # ========================================================
    # PREDICTION FOR LOGGING
    # ========================================================

    if people > 0:

        prediction = "person"

    else:

        prediction = "no_person"


    # ========================================================
    # DISPLAY LIVE STATISTICS
    # ========================================================

    cv2.putText(
        frame,
        f"People: {people}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Best confidence: {best_confidence:.2f}",
        (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Inference: {latency:.1f} ms",
        (20, 90),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    cv2.putText(
        frame,
        f"Model FPS: {fps:.2f}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SAVE RESULT EVERY N FRAMES
    # ========================================================

    if frame_id % SAVE_EVERY == 0:

        now = datetime.now()

        timestamp = now.strftime(
            "%Y-%m-%d_%H-%M-%S-%f"
        )


        image_path = (
            f"results/images/"
            f"frame_{frame_id}_{timestamp}.jpg"
        )


        # Save the annotated image
        cv2.imwrite(
            image_path,
            frame
        )


        # Save inference statistics
        writer.writerow([
            timestamp,
            frame_id,
            prediction,
            round(best_confidence, 4),
            people,
            round(latency, 3),
            round(fps, 3),
            image_path
        ])


        # Force CSV data to disk immediately
        csv_file.flush()


        print(
            f"Saved frame {frame_id} | "
            f"{prediction} | "
            f"confidence={best_confidence:.2f} | "
            f"{latency:.1f} ms"
        )


    # ========================================================
    # DISPLAY CAMERA
    # ========================================================

    cv2.imshow(
        "YOLOS-Tiny Human Detection",
        frame
    )


    # Press q to exit

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

csv_file.close()


# ============================================================
# FINAL STATISTICS
# ============================================================

total_time = (
    time.perf_counter() - start_program
)


if len(latencies) > 0:

    avg_latency = (
        sum(latencies) / len(latencies)
    )

    min_latency = min(latencies)

    max_latency = max(latencies)

    avg_model_fps = (
        1000 / avg_latency
        if avg_latency > 0
        else 0
    )

else:

    avg_latency = 0

    min_latency = 0

    max_latency = 0

    avg_model_fps = 0


print()
print("===================================")
print("FINAL INFERENCE STATISTICS")
print("===================================")

print("Total frames:", frame_id)

print(
    "Average latency:",
    round(avg_latency, 2),
    "ms"
)

print(
    "Minimum latency:",
    round(min_latency, 2),
    "ms"
)

print(
    "Maximum latency:",
    round(max_latency, 2),
    "ms"
)

print(
    "Average model FPS:",
    round(avg_model_fps, 2)
)

print(
    "Total runtime:",
    round(total_time, 2),
    "seconds"
)

print()
print(
    "CSV saved at:",
    csv_path
)

print(
    "Images saved in:",
    "results/images/"
)