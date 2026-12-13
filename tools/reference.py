"""Generate independent CPU inference references for the browser parity test."""
import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn.functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.utils.ops import non_max_suppression

ROOT = Path(__file__).resolve().parents[1]


def binary(array):
    return base64.b64encode(array.tobytes()).decode("ascii")


def reference(session, image):
    scale = 320 / max(image.shape[:2])
    image = cv2.resize(image, tuple(round(dimension * scale) for dimension in image.shape[1::-1]))
    height, width = image.shape[:2]
    letterboxed = LetterBox((320, 320), auto=False)(image=image)
    ratio = min(320 / width, 320 / height)
    size = (round(width * ratio), round(height * ratio))
    pad = ((320 - size[0]) // 2, (320 - size[1]) // 2)
    tensor = np.ascontiguousarray(letterboxed[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255
    predicted, prototypes = session.run(None, {session.get_inputs()[0].name: tensor})
    boxes = non_max_suppression(
        torch.from_numpy(predicted), conf_thres=0.35, iou_thres=0.45, nc=1, max_det=24,
    )[0]
    channels, ph, pw = prototypes.shape[1:]
    masks = torch.zeros((height, width), dtype=torch.bool)
    confidence = None
    if len(boxes):
        logits = (boxes[:, 6:] @ torch.from_numpy(prototypes[0]).view(channels, -1)).view(-1, ph, pw)
        grid_x = torch.arange(pw).reshape(1, 1, pw)
        grid_y = torch.arange(ph).reshape(1, ph, 1)
        x1, y1, x2, y2 = (boxes[:, :4] * torch.tensor([pw, ph, pw, ph]) / 320).split(1, 1)
        keep = (grid_x >= x1[:, :, None]) & (grid_x < x2[:, :, None]) & (
            grid_y >= y1[:, :, None]) & (grid_y < y2[:, :, None])
        xx = 2 * (pad[0] + (torch.arange(width) + 0.5) * size[0] / width) / 320 - 1
        yy = 2 * (pad[1] + (torch.arange(height) + 0.5) * size[1] / height) / 320 - 1
        gy, gx = torch.meshgrid(yy, xx, indexing="ij")
        grid = torch.stack((gx, gy), dim=-1)[None].repeat(len(boxes), 1, 1, 1)
        mapped = F.grid_sample((logits * keep)[:, None], grid,
                               padding_mode="border", align_corners=False)[:, 0] > 0
        masks = mapped.any(dim=0)
        positive = mapped.flatten(start_dim=1).any(dim=1)
        if positive.any():
            confidence = float(boxes[positive, 4].max())
    return {
        "width": width, "height": height, "area": float(masks.float().mean()),
        "confidence": confidence, "mask": binary(masks.numpy().astype("uint8")),
        "rgba": binary(cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)), "input": binary(tensor),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model = ROOT / "assets/fire-seg-320.onnx"
    onnx.checker.check_model(model, full_check=True)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])
    torch.set_num_threads(2)
    cases = {}
    source = ROOT / "tests/fixtures"
    fire = cv2.imread(str(source / "fire.jpg"))
    for name, image in {
        "fire": fire,
        "fire-portrait": cv2.rotate(fire, cv2.ROTATE_90_CLOCKWISE),
        "no-fire": cv2.imread(str(source / "no-fire.jpg")),
    }.items():
        cases[name] = reference(session, image)
        case = cases[name]
        print(f"{name}: {case['width']}x{case['height']}, area={case['area']:.5f}, confidence={case['confidence']}")
    args.output.write_text(json.dumps(cases), encoding="utf-8")


if __name__ == "__main__":
    main()
