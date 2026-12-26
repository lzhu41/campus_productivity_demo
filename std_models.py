"""Converts the official PaddleOCR models to the folders the model services read.

Run with the official pipeline's own Python (it has paddle2onnx): std_models.py TARGET
The models are downloaded by PaddleOCR itself into PADDLE_PDX_CACHE_HOME.
"""
import subprocess
import sys
from pathlib import Path

from std_ocr import MODELS, build


def best_only(model):
    """Per time step only the best character and its probability leave the service.

    That is all the official decoder reads, and the full table (18,000 characters per step) is
    some 90 MB per batch, several seconds on the wire. std_ocr.py puts it back into a table.
    """
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops
    top = ops.topk(model.output(0).get_node().input_value(0), 1, -1, "max", "value", index_element_type="i32")
    pair = ops.concat([top.output(0), ops.convert(top.output(1), "f32")], -1)
    return ov.Model([ops.result(pair)], model.get_parameters(), model.get_friendly_name())


def convert(target):
    import openvino as ov
    build()  # downloads whatever is missing
    from paddlex.utils.cache import CACHE_DIR
    for folder, name in MODELS.values():
        source = Path(CACHE_DIR)/"official_models"/name
        out = Path(target)/folder/"1"
        out.mkdir(parents=True, exist_ok=True)
        onnx = out/"model.onnx"
        model_file = "inference.json" if (source/"inference.json").is_file() else "inference.pdmodel"
        subprocess.run([str(Path(sys.executable).with_name("paddle2onnx")), "--model_dir", str(source),
                        "--model_filename", model_file, "--params_filename", "inference.pdiparams",
                        "--save_file", str(onnx)], check=True)
        model = ov.convert_model(onnx)
        if folder == "rec":
            model = best_only(model)
        model.input(0).get_tensor().set_names({"x"})
        model.output(0).get_tensor().set_names({"fetch_name_0"})
        ov.save_model(model, out/"model.xml", compress_to_fp16=False)  # FP32, as published
        onnx.unlink()
        print("ready", folder, model.input(0).partial_shape)


if __name__ == "__main__":
    convert(sys.argv[1])
