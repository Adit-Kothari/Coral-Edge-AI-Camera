from pycoral.utils.edgetpu import make_interpreter

models = [
    "models/deit_coral/TPU_spatial_extractor.tflite",
    "models/deit_coral/TPU_temporal_extractor.tflite"
]

for model_path in models:

    print("\nLoading:", model_path)

    interpreter = make_interpreter(model_path)
    interpreter.allocate_tensors()

    print("INPUTS:")

    for x in interpreter.get_input_details():
        print(
            "shape =", x["shape"],
            "dtype =", x["dtype"],
            "quantization =", x["quantization"]
        )

    print("OUTPUTS:")

    for x in interpreter.get_output_details():
        print(
            "shape =", x["shape"],
            "dtype =", x["dtype"],
            "quantization =", x["quantization"]
        )

print("\nBoth models loaded successfully.")