from time import perf_counter

import onnx

import torch
from torchvision.models import resnet18


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)

    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    return model, checkpoint

def export_fp32(model, img_size, output_path):
    example = torch.zeros(1, 3, img_size, img_size)

    start = perf_counter()
    torch.onnx.export(
        model,
        example,
        output_path,
        dynamo=False,
        opset_version=17,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
    )
    export_time = perf_counter() - start

    graph = onnx.load(output_path)
    onnx.checker.check_model(graph)
    operations = [node.op_type for node in graph.graph.node]

    return {
        "export_time_s": export_time,
        "Conv": operations.count("Conv"),
        "BatchNormalization": operations.count("BatchNormalization"),
    }