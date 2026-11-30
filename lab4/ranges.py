import numpy as np
import onnx
from onnx import numpy_helper


def analyze_ranges(model_path):
    graph = onnx.load(model_path).graph
    weights = {item.name: item for item in graph.initializer}
    results = []

    for node in graph.node:
        if node.op_type != "Conv":
            continue

        kernel = numpy_helper.to_array(weights[node.input[1]])
        channel_max = np.max(np.abs(kernel), axis=(1, 2, 3))
        ratio = float(np.max(channel_max) / np.median(channel_max))

        results.append({"name": node.name, "r": ratio})

    results.sort(key=lambda row: row["r"], reverse=True)
    return results


if __name__ == "__main__":
    results = analyze_ranges("lab4_fp32.onnx")
    median_r = np.median([row["r"] for row in results])

    print("Кількість згорток:", len(results))
    print("Три згортки з найбільшим r:")
    for row in results[:3]:
        print(f"{row['name']}: r = {row['r']:.4f}")

    print(f"Медіана r за всіма згортками: {median_r:.4f}")
    print(f"log2 від медіани r: {np.log2(median_r):.4f} біта")