from pathlib import Path
from time import perf_counter
from torch.utils.data import DataLoader

import onnx
from PIL import Image
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process

from calibrate import select_calibration_rows
from evaluate import (
    TestImages, compare_quality, create_session, make_transform, read_test_rows,
)
from model import load_model


class CalibrationImages(CalibrationDataReader):
    def __init__(self, data_dir, rows, classes, img_size):
        self.folder = Path(data_dir) / "seg_train" / "seg_train"
        self.rows = iter(rows)
        self.classes = classes
        self.transform = make_transform(img_size)

    def get_next(self):
        row = next(self.rows, None)
        if row is None:
            return None

        label = row["label"]
        class_name = self.classes[int(label)] if label.isdigit() else label
        path = self.folder / class_name / row["file"]

        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))

        return {"input": tensor.unsqueeze(0).numpy()}


def quantize_model(prepared_path, output_path, reader, per_channel=True):
    start = perf_counter()

    quantize_static(
        model_input=prepared_path,
        model_output=output_path,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )

    return perf_counter() - start

def test_per_tensor(model_path, split_path, data_dir):
    _, info = load_model(model_path)
    classes = info["classes"]
    img_size = info["img_size"]

    rows = select_calibration_rows(split_path)
    reader = CalibrationImages(data_dir, rows, classes, img_size)

    output_path = "lab4_int8_per_tensor.onnx"
    elapsed = quantize_model(
        "lab4_prepared.onnx", output_path, reader, per_channel=False
    )
    onnx.checker.check_model(output_path)
    print(f"Потензорну модель збережено. Час квантизації: {elapsed:.3f} с")

    test_rows = read_test_rows(split_path)
    dataset = TestImages(data_dir, test_rows, classes, img_size)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    fp32_session = create_session("lab4_fp32.onnx")
    int8_session = create_session(output_path)
    return compare_quality(fp32_session, int8_session, loader)

if __name__ == "__main__":
    _, info = load_model("../lab3/lab3_model.pt")
    rows = select_calibration_rows("../lab3/split.csv")
    reader = CalibrationImages("C:/Intel", rows, info["classes"], info["img_size"])

    prepared_path = "lab4_prepared.onnx"
    output_path = "lab4_int8.onnx"

    quant_pre_process("lab4_fp32.onnx", prepared_path, skip_symbolic_shape=True)
    elapsed = quantize_model(prepared_path, output_path, reader)

    onnx.checker.check_model(output_path)
    print(f"Оброблено калібрувальних зображень у вибірці: {len(rows)}")
    print(f"Час квантизації: {elapsed:.3f} с")
    print(f"Збережено: {output_path}")