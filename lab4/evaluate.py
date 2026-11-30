import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import transforms

from model import load_model


def read_test_rows(split_path):
    with open(split_path, encoding="utf-8-sig", newline="") as file:
        return [row for row in csv.DictReader(file) if row["part"] == "test"]


def make_transform(img_size):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


class TestImages(torch.utils.data.Dataset):
    def __init__(self, data_dir, rows, classes, img_size):
        self.folder = Path(data_dir) / "seg_test" / "seg_test"
        self.rows = rows
        self.classes = classes
        self.transform = make_transform(img_size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        label = row["label"]

        if label.isdigit():
            class_index = int(label)
        else:
            class_index = self.classes.index(label)

        path = self.folder / self.classes[class_index] / row["file"]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))

        return tensor, class_index


def create_session(onnx_path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1

    return ort.InferenceSession(
        str(onnx_path),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )


def compare_export(model, session, loader):
    labels = []
    pytorch_outputs = []
    onnx_outputs = []

    with torch.no_grad():
        for images, batch_labels in loader:
            pytorch_logits = model(images).numpy()
            onnx_logits = session.run(["logits"], {"input": images.numpy()})[0]

            labels.extend(batch_labels.tolist())
            pytorch_outputs.append(pytorch_logits)
            onnx_outputs.append(onnx_logits)

    pytorch_outputs = np.concatenate(pytorch_outputs)
    onnx_outputs = np.concatenate(onnx_outputs)

    pytorch_classes = pytorch_outputs.argmax(axis=1)
    onnx_classes = onnx_outputs.argmax(axis=1)

    return {
        "Кількість зображень": len(labels),
        "Максимальна різниця логітів": float(
            np.max(np.abs(onnx_outputs - pytorch_outputs))
        ),
        "Частка однакових передбачень": float(
            np.mean(onnx_classes == pytorch_classes)
        ),
        "Macro-F1 PyTorch": f1_score(labels, pytorch_classes, average="macro"),
        "Macro-F1 ONNX FP32": f1_score(labels, onnx_classes, average="macro"),
    }

def compare_quality(fp32_session, int8_session, loader):
    labels = []
    fp32_predictions = []
    int8_predictions = []

    for images, batch_labels in loader:
        inputs = {"input": images.numpy()}
        fp32_logits = fp32_session.run(["logits"], inputs)[0]
        int8_logits = int8_session.run(["logits"], inputs)[0]

        labels.extend(batch_labels.tolist())
        fp32_predictions.extend(fp32_logits.argmax(axis=1))
        int8_predictions.extend(int8_logits.argmax(axis=1))

    labels = np.array(labels)
    fp32_predictions = np.array(fp32_predictions)
    int8_predictions = np.array(int8_predictions)

    fp32_correct = fp32_predictions == labels
    int8_correct = int8_predictions == labels

    b = int(np.sum(int8_correct & ~fp32_correct))
    c = int(np.sum(fp32_correct & ~int8_correct))
    n = len(labels)

    return {
        "Кількість зображень": n,
        "Macro-F1 FP32": float(f1_score(labels, fp32_predictions, average="macro")),
        "Macro-F1 INT8": float(f1_score(labels, int8_predictions, average="macro")),
        "Accuracy FP32": float(fp32_correct.mean()),
        "Accuracy INT8": float(int8_correct.mean()),
        "Згода передбачень": float(np.mean(fp32_predictions == int8_predictions)),
        "b": b,
        "c": c,
        "Різниця accuracy (INT8 − FP32)": (b - c) / n,
        "Стандартна похибка різниці": float(np.sqrt(b + c) / n),
    }

if __name__ == "__main__":
    model, info = load_model("../lab3/lab3_model.pt")
    rows = read_test_rows("../lab3/split.csv")
    dataset = TestImages("C:/Intel", rows, info["classes"], info["img_size"])
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    session = create_session("lab4_fp32.onnx")

    results = compare_export(model, session, loader)
    for name, value in results.items():
        print(f"{name}: {value}")

    int8_session = create_session("lab4_int8.onnx")
    quality = compare_quality(session, int8_session, loader)

    print("\nПорівняння FP32 та INT8")
    for name, value in quality.items():
        print(f"{name}: {value}")