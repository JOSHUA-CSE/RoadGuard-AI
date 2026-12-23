"""Train YOLO26n on the 120-image RoadGuard AI synthetic pothole dataset and export to ONNX.

Usage (from repository root, using the .venv created for CPU training):
    .venv\\Scripts\\python.exe training\\train_yolo26n.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

TRAIN_DIR = Path(__file__).resolve().parent
ROOT = TRAIN_DIR.parent
DATA_YAML = TRAIN_DIR / "data.yaml"
RUNS_DIR = TRAIN_DIR / "runs"
MODEL_OUT = ROOT / "controllers" / "roadguard_controller" / "models" / "pothole_yolo26n.onnx"

EPOCHS = 55
IMGSZ = 640
BATCH = 16


def main() -> None:
    if not DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {DATA_YAML}. Run generate_dataset.py first.")

    model = YOLO("yolo26n.pt")
    results = model.train(
        data=str(DATA_YAML),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        device="cpu",
        workers=2,
        patience=18,
        project=str(RUNS_DIR),
        name="yolo26n_pothole",
        exist_ok=True,
        mosaic=0.4,
        fliplr=0.5,
        flipud=0.0,
        degrees=0.0,     # Keep horizon level for ground-plane camera calibration
        scale=0.35,
        translate=0.10,
        hsv_h=0.015,
        hsv_s=0.40,
        hsv_v=0.40,
        seed=2026,
        deterministic=True,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"Trained weights not found at {best_pt}")

    # Evaluate final best checkpoint on val split
    best_model = YOLO(str(best_pt))
    metrics = best_model.val(data=str(DATA_YAML), imgsz=IMGSZ, device="cpu", workers=0)
    print(
        f"[VAL] mAP50={metrics.box.map50:.4f} | mAP50-95={metrics.box.map:.4f} | "
        f"P={metrics.box.mp:.4f} | R={metrics.box.mr:.4f}"
    )

    # Export to ONNX for lightweight CPU runtime inside Webots and webots.cloud
    onnx_path = Path(
        best_model.export(
            format="onnx",
            imgsz=IMGSZ,
            dynamic=False,
            simplify=False,
        )
    )
    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, MODEL_OUT)

    # Inspect exported ONNX graph I/O with onnxruntime so the controller parser matches exactly
    sess = ort.InferenceSession(str(MODEL_OUT), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    outs = sess.get_outputs()
    dummy = np.zeros(inp.shape, dtype=np.float32)
    y = sess.run(None, {inp.name: dummy})
    print(f"[ONNX] Saved: {MODEL_OUT} ({MODEL_OUT.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"[ONNX] Input:  name={inp.name} shape={inp.shape} type={inp.type}")
    for o, arr in zip(outs, y):
        print(f"[ONNX] Output: name={o.name} shape={arr.shape} dtype={arr.dtype}")


if __name__ == "__main__":
    main()
