import argparse
import csv
import json
import platform
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader

from benchmark import benchmark
from calibrate import select_calibration_rows
from evaluate import TestImages, compare_export, compare_quality, create_session
from model import export_fp32, load_model
from quantize import CalibrationImages, quantize_model
from ranges import analyze_ranges


def cpu_name():
    if platform.system() == "Windows":
        import winreg

        key = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key) as cpu:
            return winreg.QueryValueEx(cpu, "ProcessorNameString")[0].strip()

    if platform.system() == "Darwin":
        return subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()

    return platform.processor() or platform.machine()


def row_stats(rows):
    return {
        "count": len(rows),
        "name_sum": sum(int(Path(row["file"]).stem) for row in rows),
    }


def run(model_path, split_path, data_dir):
    print("1/5. Перевірка даних та експорт FP32", flush=True)
    model, info = load_model(model_path)
    classes = info["classes"]
    img_size = info["img_size"]

    with open(split_path, encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))

    train_rows = [row for row in rows if row["part"] == "train"]
    test_rows = [row for row in rows if row["part"] == "test"]
    split = {"train": row_stats(train_rows), "test": row_stats(test_rows)}

    expected = {
        "train": {"count": 1200, "name_sum": 11993084},
        "test": {"count": 1502, "name_sum": 33351444},
    }
    if split != expected:
        raise ValueError(f"Поділ відрізняється від контрольного: {split}")

    dataset = TestImages(data_dir, test_rows, classes, img_size)
    loader = DataLoader(dataset, batch_size=64, shuffle=False)

    fp32_path = "lab4_fp32.onnx"
    export = export_fp32(model, img_size, fp32_path)
    fp32_session = create_session(fp32_path)
    export.update(compare_export(model, fp32_session, loader))

    print("2/5. Перевірка калібрувальної вибірки", flush=True)
    calibration_rows = select_calibration_rows(split_path)
    calibration = row_stats(calibration_rows)
    counts = Counter()

    for row in calibration_rows:
        label = row["label"]
        name = classes[int(label)] if label.isdigit() else label
        counts[name] += 1

    calibration["classes"] = dict(counts)
    expected_counts = {
        "buildings": 40, "forest": 35, "glacier": 36,
        "mountain": 33, "sea": 29, "street": 27,
    }
    if calibration != {
        "count": 200, "name_sum": 1921470, "classes": expected_counts
    }:
        raise ValueError(f"Перевірте калібрувальну вибірку: {calibration}")

    print("3/5. Аналіз діапазонів і підготовка графа", flush=True)
    ranges = analyze_ranges(fp32_path)
    median_r = float(np.median([row["r"] for row in ranges]))
    prepared = "lab4_prepared.onnx"
    quant_pre_process(fp32_path, prepared, skip_symbolic_shape=True)

    print("4/5. Квантизація й перевірка якості", flush=True)
    quality = {}
    variants = {
        "per_channel": ("lab4_int8.onnx", True),
        "per_tensor": ("lab4_int8_per_tensor.onnx", False),
    }

    for name, (path, per_channel) in variants.items():
        print(f"  Варіант {name}", flush=True)
        reader = CalibrationImages(data_dir, calibration_rows, classes, img_size)
        elapsed = quantize_model(prepared, path, reader, per_channel)
        onnx.checker.check_model(path)

        metrics = compare_quality(fp32_session, create_session(path), loader)
        b, c = metrics["b"], metrics["c"]
        metrics["quantization_time_s"] = elapsed
        metrics["above_noise"] = bool(abs(b - c) > 2 * np.sqrt(b + c))
        quality[name] = metrics

    print("5/5. Вимірювання затримки", flush=True)
    latency = benchmark(model_path, split_path, data_dir)
    fp32 = latency["FP32"]
    int8 = latency["INT8"]
    fp_rounds = fp32["round_p50_ms"]
    int_rounds = int8["round_p50_ms"]

    return {
        "environment": {
            "cpu": cpu_name(),
            "os": platform.platform(),
            "python": platform.python_version(),
            "pytorch": str(torch.__version__),
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
            "provider": "CPUExecutionProvider",
            "intra_op_threads": 1,
            "inter_op_threads": 1,
            "quality_batch_size": 64,
            "latency_batch_size": 1,
        },
        "split": split,
        "export": export,
        "calibration": calibration,
        "quality": quality,
        "ranges": {
            "convolutions": ranges,
            "median_r": median_r,
            "log2_median_r": float(np.log2(median_r)),
        },
        "latency": latency,
        "comparison": {
            "size_ratio": fp32["size_mb"] / int8["size_mb"],
            "p50_ratio": fp32["p50_ms"] / int8["p50_ms"],
            "p95_ratio": fp32["p95_ms"] / int8["p95_ms"],
            "round_intervals_disjoint": (
                max(int_rounds) < min(fp_rounds)
                or max(fp_rounds) < min(int_rounds)
            ),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--data-dir", required=True)
    args = parser.parse_args()

    results = run(args.model, args.split, args.data_dir)

    with open("lab4_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=2)

    print("Збережено lab4_results.json")
    for name in ("FP32", "INT8"):
        result = results["latency"][name]
        print(f"{name}: p50 = {result['p50_ms']:.3f} мс, "
              f"p95 = {result['p95_ms']:.3f} мс")
        print("Медіани раундів:", [round(x, 3) for x in result["round_p50_ms"]])
    print("Порівняння:", results["comparison"])