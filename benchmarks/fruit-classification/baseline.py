#!/usr/bin/env python3
"""The Python side of the comparison: the Kaggle notebook's frozen-backbone pipeline.

Pillow loads and resizes, ONNX Runtime runs the frozen backbone, scikit-learn fits the
Dense/softmax equivalent (multinomial LogisticRegression) and computes the same metrics.
Everything, including imports and process startup, is timed end to end by benchmark.py.

    source ~/.venvs/telvax-dev/bin/activate
    python baseline.py

Writes baseline_result.json with the same shape as the Telvax program's telvax_result.json.
"""

import csv
import json
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10's C -> alpha deprecation

HERE = Path(__file__).resolve().parent
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
C = 1.0
ITERATIONS = 200


def read_csv(name: str) -> tuple[list[str], list[str]]:
    with (HERE / name).open(newline="") as f:
        rows = list(csv.DictReader(f))
    return [r["file"] for r in rows], [r["label"] for r in rows]


def load_images(paths: list[str]) -> list[np.ndarray]:
    """std.image.load -> resize(160,160) -> normalize(ImageNet mean/std) -> flat pixels."""
    out = []
    for p in paths:
        with Image.open(HERE / p) as im:
            rgb = im.convert("RGB").resize((160, 160), Image.Resampling.BILINEAR)
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        out.append(((arr - MEAN) / STD).reshape(-1))
    return out


def extract(session: ort.InferenceSession, pixels: list[np.ndarray]) -> list[list[float]]:
    """One batched ONNX Runtime call -> "features", one row per image in input order."""
    if not pixels:
        return []
    batch = np.stack(pixels).reshape(len(pixels), 160, 160, 3)
    return session.run(["features"], {"input": batch})[0].tolist()


def main() -> None:
    t0 = time.perf_counter()

    session = ort.InferenceSession(
        str(HERE / "backbone.onnx"),
        sess_options=ort.SessionOptions(),
        providers=["CPUExecutionProvider"],
    )
    train_paths, y_train = read_csv("train.csv")
    test_paths, y_test = read_csv("test.csv")

    t1 = time.perf_counter()
    train_pixels = load_images(train_paths)
    test_pixels = load_images(test_paths)

    t2 = time.perf_counter()
    x_train = extract(session, train_pixels)
    x_test = extract(session, test_pixels)

    t3 = time.perf_counter()
    # The notebook's trainable Dense/softmax head over frozen features.
    head = LogisticRegression(C=C, solver="lbfgs", max_iter=ITERATIONS)
    head.fit(np.asarray(x_train, dtype=np.float32), y_train)
    predicted = head.predict(np.asarray(x_test, dtype=np.float32)).tolist()

    t4 = time.perf_counter()
    report = {
        "labels": y_test,
        "predictions": predicted,
        "accuracy": float(accuracy_score(y_test, predicted)),
        "precision_macro": float(
            precision_score(y_test, predicted, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predicted, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(y_test, predicted, average="macro", zero_division=0)),
        "classification_report": classification_report(y_test, predicted, zero_division=0),
        "stages_s": {
            "load_s": t2 - t1,
            "inference_s": t3 - t2,
            "train_s": t4 - t3,
            "metrics_s": time.perf_counter() - t4,
        },
    }
    (HERE / "baseline_result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, sort_keys=True))
    print(f"python total {time.perf_counter() - t0:.3f}s")


if __name__ == "__main__":
    main()
