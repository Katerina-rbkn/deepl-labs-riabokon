from pathlib import Path
from time import perf_counter

import numpy as np

from evaluate import TestImages, create_session, read_test_rows
from model import load_model


def measure_round(session, inputs):
    for _ in range(20):
        session.run(None, inputs)

    times = []
    for _ in range(100):
        start = perf_counter()
        session.run(None, inputs)
        end = perf_counter()

        times.append((end - start) * 1000)

    return times


def benchmark(model_path, split_path, data_dir):
    _, info = load_model(model_path)
    rows = read_test_rows(split_path)
    dataset = TestImages(data_dir, rows, info["classes"], info["img_size"])

    image, _ = dataset[0]
    inputs = {"input": image.unsqueeze(0).numpy()}

    files = {"FP32": "lab4_fp32.onnx", "INT8": "lab4_int8.onnx"}
    sessions = {name: create_session(path) for name, path in files.items()}
    rounds = {"FP32": [], "INT8": []}

    for number in range(1, 4):
        for name in ("FP32", "INT8"):
            times = measure_round(sessions[name], inputs)
            rounds[name].append(times)
        print(f"Раунд {number}/3 завершено", flush=True)

    results = {}
    for name, measurements in rounds.items():
        all_times = np.concatenate(measurements)
        results[name] = {
            "size_mb": Path(files[name]).stat().st_size / 1_000_000,
            "p50_ms": float(np.percentile(all_times, 50)),
            "p95_ms": float(np.percentile(all_times, 95)),
            "round_p50_ms": [float(np.median(times)) for times in measurements],
            "times_ms": measurements,
        }

    return results


if __name__ == "__main__":
    results = benchmark("../lab3/lab3_model.pt", "../lab3/split.csv", "C:/Intel")

    for name, result in results.items():
        print(f"\n{name}")
        print(f"Розмір: {result['size_mb']:.3f} МБ")
        print(f"p50: {result['p50_ms']:.3f} мс")
        print(f"p95: {result['p95_ms']:.3f} мс")
        print("p50 за раундами:", [round(x, 3) for x in result["round_p50_ms"]])

    speedup = results["FP32"]["p50_ms"] / results["INT8"]["p50_ms"]
    print(f"\nВідношення p50 FP32 / INT8: {speedup:.3f}")