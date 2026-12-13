"""Verify the reviewed checkpoint and export it inside a credential-free sandbox."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import urllib.request

REVISION = "58c7f754760e6eb320e29012c5fd27625eeb55e4"
CHECKSUM = "51f50926a8170b97a12da0c44a8e4e7fd38196c1284ea8459ab21287f0ae0c28"
MODEL = "sreeharivp23/fire-segmentation-yolo11n"
FILENAME = "fire_seg_yolo11n.pt"


def verify(path):
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != CHECKSUM:
        raise ValueError("Checkpoint SHA-256 does not match the reviewed revision.")


def export(weights, destination):
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_CONFIG_DIR"] = "/tmp/ultralytics"
    import onnx
    import onnxruntime as ort
    import numpy as np
    import torch
    from ultralytics import YOLO

    detector = YOLO(weights)
    if detector.task != "segment" or detector.names != {0: "fire"}:
        raise ValueError(f"Unexpected checkpoint: {detector.task}, {detector.names}")
    model_path = detector.export(
        format="onnx", imgsz=320, batch=1, opset=17, dynamic=False,
        simplify=False, nms=False, half=False, device="cpu",
    )
    graph = onnx.load(model_path)
    for index in reversed(range(len(graph.metadata_props))):
        if graph.metadata_props[index].key == "date":
            del graph.metadata_props[index]
    onnx.save(graph, model_path)
    onnx.checker.check_model(model_path, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    model = ort.InferenceSession(model_path, options, providers=["CPUExecutionProvider"])
    inputs = model.get_inputs()
    outputs = model.get_outputs()
    shapes = [[1, 37, 2100], [1, 32, 80, 80]]
    if len(inputs) != 1 or inputs[0].shape != [1, 3, 320, 320]:
        raise ValueError(f"Unexpected input: {inputs}")
    if [out.shape for out in outputs] != shapes or any(
        info.type != "tensor(float)" for info in [*inputs, *outputs]
    ):
        raise ValueError(f"Unexpected outputs: {outputs}")
    sample = np.random.default_rng(42).random(inputs[0].shape, dtype=np.float32)
    result = model.run(None, {inputs[0].name: sample})
    if not all(np.isfinite(tensor).all() for tensor in result):
        raise ValueError("Non-finite model output")
    detector.model.eval()
    with torch.inference_mode():
        predictions, (_, _, prototypes) = detector.model(torch.from_numpy(sample))
    for native, exported in zip([predictions, prototypes], result, strict=True):
        actual = native.numpy()
        np.testing.assert_allclose(actual, exported, rtol=2e-3, atol=5e-4)
        print(f"Native/ONNX {actual.shape}: max absolute error {np.max(np.abs(actual - exported)):.7f}")
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / "fire-seg-320.onnx"
    shutil.copyfile(model_path, target)
    with target.open("rb") as binary:
        checksum = hashlib.file_digest(binary, "sha256").hexdigest()
    manifest = {
        "revision": REVISION, "checkpointSha256": CHECKSUM,
        "onnxSha256": checksum, "opset": 17, "classes": ["fire"],
        "input": {"name": inputs[0].name, "shape": inputs[0].shape},
        "outputs": [{"name": out.name, "shape": out.shape} for out in outputs],
    }
    (destination / "fire-seg-320.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["download", "export"])
    parser.add_argument("--weights", type=Path, default=Path(FILENAME))
    parser.add_argument("--output", type=Path, default=Path("assets"))
    args = parser.parse_args()
    if args.action == "download":
        url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{FILENAME}"
        with urllib.request.urlopen(url, timeout=60) as response, args.weights.open("wb") as file:
            shutil.copyfileobj(response, file)
        verify(args.weights)
    else:
        verify(args.weights)
        export(args.weights, args.output)


if __name__ == "__main__":
    main()
