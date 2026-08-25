import cv2
import csv
import os
import time
import numpy as np

from datetime import datetime
from pycoral.utils.edgetpu import make_interpreter


# ============================================================
# MODEL PATHS
# ============================================================

SPATIAL_MODEL = (
    "models/deit_coral/"
    "TPU_spatial_extractor.tflite"
)

TEMPORAL_MODEL = (
    "models/deit_coral/"
    "TPU_temporal_extractor.tflite"
)


# ============================================================
# RESULT FOLDERS
# ============================================================

os.makedirs("results_deit", exist_ok=True)
os.makedirs("results_deit/images", exist_ok=True)

csv_file = open(
    "results_deit/inference_log.csv",
    "w",
    newline="",
    encoding="utf-8"
)

writer = csv.writer(csv_file)

writer.writerow([
    "timestamp",
    "clip_id",
    "end_frame",
    "prediction",
    "violence_score",
    "normal_score",
    "avg_spatial_ms",
    "temporal_ms",
    "total_model_ms",
    "image"
])


# ============================================================
# QUANTIZATION HELPERS
# ============================================================

def dequantize(x, details):

    scale, zero = details["quantization"]

    if scale == 0:
        return x.astype(np.float32)

    return (
        x.astype(np.float32) - zero
    ) * scale


def quantize(x, details):

    dtype = details["dtype"]

    if np.issubdtype(dtype, np.floating):
        return x.astype(dtype)

    scale, zero = details["quantization"]

    if scale == 0:
        return x.astype(dtype)

    q = np.round(
        x / scale + zero
    )

    limits = np.iinfo(dtype)

    q = np.clip(
        q,
        limits.min,
        limits.max
    )

    return q.astype(dtype)


# ============================================================
# LOAD EDGE TPU MODELS
# ============================================================

print("Loading spatial DeiT model...")

spatial = make_interpreter(
    SPATIAL_MODEL
)

spatial.allocate_tensors()

print("Spatial model loaded.")


print("Loading temporal transformer...")

temporal = make_interpreter(
    TEMPORAL_MODEL
)

temporal.allocate_tensors()

print("Temporal model loaded.")


# ============================================================
# MODEL DETAILS
# ============================================================

sp_in = spatial.get_input_details()[0]
sp_out = spatial.get_output_details()[0]

temp_inputs = temporal.get_input_details()
temp_out = temporal.get_output_details()[0]


print("\nSpatial input:")
print(sp_in)

print("\nSpatial output:")
print(sp_out)

print("\nTemporal inputs:")

for x in temp_inputs:
    print(x)

print("\nTemporal output:")
print(temp_out)


# ============================================================
# IDENTIFY TEMPORAL FEATURE INPUT
# ============================================================

feature_input = None
dummy_input = None

for inp in temp_inputs:

    shape = tuple(
        int(x) for x in inp["shape"]
    )

    # Author's temporal model expects
    # 16 x 192 DeiT features.
    if np.prod(shape) == 16 * 192:
        feature_input = inp
    else:
        dummy_input = inp


if feature_input is None:

    raise RuntimeError(
        "Could not find temporal feature input."
    )


feature_shape = tuple(
    int(x)
    for x in feature_input["shape"]
)

clip_length = feature_shape[-2]
feature_dim = feature_shape[-1]


print()
print("Clip length:", clip_length)
print("Feature dimension:", feature_dim)


# ============================================================
# SPATIAL INPUT SIZE
# ============================================================

sp_shape = tuple(
    int(x)
    for x in sp_in["shape"]
)

height = sp_shape[1]
width = sp_shape[2]

print(
    "Spatial input size:",
    width,
    "x",
    height
)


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


print()
print("Webcam opened.")
print("Press q to exit.")


# ============================================================
# BUFFERS
# ============================================================

features = []
spatial_times = []

frame_id = 0
clip_id = 0


last_prediction = "Collecting first 16 frames..."

last_violence = 0.0
last_normal = 0.0

last_spatial_ms = 0.0
last_temporal_ms = 0.0
last_total_ms = 0.0


# ============================================================
# CAMERA LOOP
# ============================================================

while True:

    ok, frame = cap.read()

    if not ok:

        print("Could not capture webcam frame.")

        break


    frame_id += 1

    display = frame.copy()


    # ========================================================
    # CENTER CROP CAMERA IMAGE
    # ========================================================

    fh, fw = frame.shape[:2]

    side = min(fh, fw)

    x0 = (fw - side) // 2
    y0 = (fh - side) // 2

    crop = frame[
        y0:y0 + side,
        x0:x0 + side
    ]


    # OpenCV = BGR
    # DeiT = RGB

    rgb = cv2.cvtColor(
        crop,
        cv2.COLOR_BGR2RGB
    )


    rgb = cv2.resize(
        rgb,
        (width, height),
        interpolation=cv2.INTER_AREA
    )


    # ========================================================
    # QUANTIZE CAMERA FRAME
    # ========================================================

    # Model was calibrated using image pixel data.
    real_input = rgb.astype(np.float32)

    q_input = quantize(
        real_input,
        sp_in
    )

    q_input = np.expand_dims(
        q_input,
        axis=0
    )


    spatial.set_tensor(
        sp_in["index"],
        q_input
    )


    # ========================================================
    # SPATIAL DeiT INFERENCE
    # ========================================================

    t0 = time.perf_counter()

    spatial.invoke()

    spatial_ms = (
        time.perf_counter() - t0
    ) * 1000


    spatial_times.append(
        spatial_ms
    )


    # ========================================================
    # READ DeiT FEATURE VECTOR
    # ========================================================

    raw_feature = spatial.get_tensor(
        sp_out["index"]
    )


    real_feature = dequantize(
        raw_feature,
        sp_out
    )


    real_feature = real_feature.reshape(-1)


    if real_feature.size != feature_dim:

        raise RuntimeError(
            f"Expected {feature_dim} features, "
            f"got {real_feature.size}"
        )


    features.append(
        real_feature
    )


    # ========================================================
    # RUN TEMPORAL MODEL EVERY 16 FRAMES
    # ========================================================

    new_result = False

    if len(features) == clip_length:

        clip_id += 1


        # Shape:
        #
        # 16 x 192
        #
        # becomes:
        #
        # 1 x 16 x 192

        clip = np.stack(
            features,
            axis=0
        )

        clip = clip.reshape(
            feature_shape
        )


        # Convert spatial features into the
        # temporal model's quantized representation.

        clip_q = quantize(
            clip,
            feature_input
        )


        temporal.set_tensor(
            feature_input["index"],
            clip_q
        )


        # Author's temporal model has an additional
        # dummy input.

        if dummy_input is not None:

            dummy_shape = tuple(
                int(x)
                for x in dummy_input["shape"]
            )

            dummy = np.zeros(
                dummy_shape,
                dtype=dummy_input["dtype"]
            )

            temporal.set_tensor(
                dummy_input["index"],
                dummy
            )


        # ====================================================
        # TEMPORAL TRANSFORMER INFERENCE
        # ====================================================

        t0 = time.perf_counter()

        temporal.invoke()

        temporal_ms = (
            time.perf_counter() - t0
        ) * 1000


        # ====================================================
        # READ CLASSIFICATION RESULT
        # ====================================================

        raw_output = temporal.get_tensor(
            temp_out["index"]
        )


        output = dequantize(
            raw_output,
            temp_out
        ).reshape(-1)


        violence_score = float(
            output[0]
        )


        if len(output) > 1:

            normal_score = float(
                output[1]
            )

        else:

            normal_score = (
                1.0 - violence_score
            )


        # Author's training evaluation uses
        # 0.5 on the first output.

        if violence_score > 0.5:

            prediction = (
                "VIOLENT / ANOMALOUS"
            )

        else:

            prediction = (
                "NORMAL / NON-VIOLENT"
            )


        avg_spatial_ms = (
            sum(spatial_times)
            / len(spatial_times)
        )


        total_model_ms = (
            sum(spatial_times)
            + temporal_ms
        )


        last_prediction = prediction

        last_violence = violence_score
        last_normal = normal_score

        last_spatial_ms = avg_spatial_ms
        last_temporal_ms = temporal_ms
        last_total_ms = total_model_ms


        new_result = True


        # Author evaluates independent
        # 16-frame blocks.

        features.clear()
        spatial_times.clear()


    # ========================================================
    # DISPLAY RESULT
    # ========================================================

    cv2.putText(
        display,
        last_prediction,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (0, 255, 0),
        2
    )


    cv2.putText(
        display,
        f"Violence score: {last_violence:.3f}",
        (20, 70),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"Normal score: {last_normal:.3f}",
        (20, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"Spatial avg: {last_spatial_ms:.1f} ms",
        (20, 130),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"Temporal: {last_temporal_ms:.1f} ms",
        (20, 160),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    cv2.putText(
        display,
        f"16-frame model time: {last_total_ms:.1f} ms",
        (20, 190),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ========================================================
    # SAVE EACH 16-FRAME RESULT
    # ========================================================

    if new_result:

        now = datetime.now()

        timestamp = now.isoformat(
            timespec="milliseconds"
        )

        filename_time = now.strftime(
            "%Y-%m-%d_%H-%M-%S-%f"
        )


        image_path = (
            "results_deit/images/"
            f"clip_{clip_id}_{filename_time}.jpg"
        )


        cv2.imwrite(
            image_path,
            display
        )


        writer.writerow([
            timestamp,
            clip_id,
            frame_id,
            last_prediction,
            round(last_violence, 5),
            round(last_normal, 5),
            round(last_spatial_ms, 3),
            round(last_temporal_ms, 3),
            round(last_total_ms, 3),
            image_path
        ])


        csv_file.flush()


        print(
            f"Clip {clip_id} | "
            f"{last_prediction} | "
            f"V={last_violence:.3f} | "
            f"N={last_normal:.3f} | "
            f"{last_total_ms:.1f} ms"
        )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "DeiT + Coral USB",
        display
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()

csv_file.close()

print()
print("Inference stopped.")
print(
    "Results: results_deit/inference_log.csv"
)