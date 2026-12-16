#!/usr/bin/env python3
"""Generate the deterministic synthetic fruit dataset and the frozen backbone.

This is the one-time Python step of the migration: it writes

    data/train/*.png, data/test/*.png   coloured shapes, 5 classes
    train.csv, test.csv                 columns: file,label
    backbone.onnx                       frozen CNN, NHWC float32 input [batch,160,160,3],
                                        output "features" float32 [batch,32]

The ONNX model is a small stand-in for the notebook's MobileNetV2(weights="imagenet",
include_top=False, trainable=False): it is frozen, ends in global average pooling and
produces one feature vector per image, but it is randomly initialised and tiny so the
benchmark finishes in seconds. The rest of the pipeline (preprocessing, head training,
metrics, serving) is exactly the notebook's.

Deterministic: every image, weight and CSV row comes from a fixed seed.

Usage:
    source ~/.venvs/telvax-dev/bin/activate
    python prepare.py
"""

import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SIZE = 200  # source PNGs are 200x200; both programs resize to 160x160
CLASSES = {
    "apple": (224, 32, 32),   # red
    "banana": (240, 226, 26),  # yellow
    "cherry": (216, 26, 176),  # magenta
    "grape": (44, 70, 224),    # blue
    "lime": (30, 206, 70),     # green
}
N_TRAIN = 10  # per class
N_TEST = 5  # per class
SEED = 2026


def make_image(path: Path, colour: tuple[int, int, int], rng: random.Random) -> None:
    """A coloured disc on a light background, with a small deterministic jitter."""
    img = Image.new("RGB", (SIZE, SIZE), (242, 242, 238))
    draw = ImageDraw.Draw(img)
    r = rng.randint(80, 88)
    cx = SIZE // 2 + rng.randint(-7, 7)
    cy = SIZE // 2 + rng.randint(-7, 7)
    tint = tuple(max(0, min(255, c + rng.randint(-3, 3))) for c in colour)
    draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=tint)
    img.save(path, format="PNG")


def write_split(name: str, n: int, rng: random.Random) -> list[list[str]]:
    folder = HERE / "data" / name
    folder.mkdir(parents=True, exist_ok=True)
    rows = [["file", "label"]]
    for label, colour in CLASSES.items():
        for i in range(n):
            fname = f"{label}_{i:02d}.png"
            make_image(folder / fname, colour, rng)
            rows.append([f"data/{name}/{fname}", label])
    with (HERE / f"{name}.csv").open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    return rows


class Backbone(nn.Module):
    """Frozen feature extractor: two convolutions then global average pooling.

    The input is NHWC [batch,160,160,3], the exact tensor std.image gives; the module
    permutes it to NCHW internally so Telvax does not have to transpose anything. A
    dynamic batch lets one run classify all the images of a split.
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 3, 1, 2)
        h = F.relu(self.conv1(x))
        h = F.relu(self.conv2(h))
        h = F.adaptive_avg_pool2d(h, (1, 1))
        return h.reshape(x.shape[0], 32)


def export_backbone() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    model = Backbone().eval()
    dummy = torch.zeros(1, 160, 160, 3, dtype=torch.float32)
    torch.onnx.export(
        model,
        dummy,
        str(HERE / "backbone.onnx"),
        input_names=["input"],
        output_names=["features"],
        # The batch dimension is dynamic so N images can be classified in one ONNX Runtime call.
        # The backbone is fully convolutional plus global average pooling, so this is a pure
        # re-export of the same graph and weights with a variable leading dimension.
        dynamic_axes={"input": {0: "batch"}, "features": {0: "batch"}},
        opset_version=13,
        do_constant_folding=True,
        dynamo=False,
    )


def main() -> None:
    rng = random.Random(SEED)
    train = write_split("train", N_TRAIN, rng)
    test = write_split("test", N_TEST, rng)
    export_backbone()
    print(
        f"wrote {len(train) - 1} train and {len(test) - 1} test images "
        f"({len(CLASSES)} classes) and backbone.onnx (input input:float32[batch,160,160,3], "
        "output features:float32[batch,32])"
    )


if __name__ == "__main__":
    main()
