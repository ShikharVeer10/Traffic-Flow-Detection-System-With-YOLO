from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np
import cv2
import torch

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

try:
    import mss
    HAS_MSS = True
except Exception:
    mss = None
    HAS_MSS = False


MODEL_SEG = r"E:\Study\VS_CODE_STUFF\PROJECTS\DLProject\crosswalkseg_v11n.pt"
MODEL_DET = r"best(5).pt"


def load_model(path: str):
    if YOLO is None:
        print("ultralytics not installed; inference disabled. Install with 'pip install ultralytics'")
        return None
    try:
        return YOLO(path)
    except Exception as e:
        print(f"Could not load model {path}: {e}")
        return None


def capture_and_show(model: Optional[object], monitor: dict, mode: str = "det") -> None:
    if not HAS_MSS:
        print("mss not installed; can't capture screen. Install with 'pip install mss'.")
        return

    device_str = "cuda" if torch.cuda.is_available() else "cpu"

    with mss.mss() as sct:
        window_name = "CrosswalkOutput"
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while True:
            sct_img = sct.grab(monitor)
            frame = np.array(sct_img)
            if frame.shape[2] == 4:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

            out = frame
            if model is not None:
                try:
                    if mode == "seg":
                        res = model.predict(source=frame, device=device_str, imgsz=416, conf=0.25)
                        out = res[0].plot(boxes=False) if res else frame
                    else:
                        res = model.predict(source=frame, device=device_str, imgsz=640, conf=0.25)
                        out = res[0].plot() if res else frame
                except Exception as e:
                    print("Inference error:", e)

            cv2.imshow(window_name, out)
            if cv2.waitKey(25) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


def main(argv=None):
    argv = argv if argv is not None else sys.argv[1:]
    p = argparse.ArgumentParser(description="Run YOLO detection/segmentation on a screen region.")
    p.add_argument("--mode", choices=["seg", "det"], default="det")
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--left", type=int, default=150)
    p.add_argument("--width", type=int, default=800)
    p.add_argument("--height", type=int, default=600)
    args = p.parse_args(argv)

    monitor = {"top": args.top, "left": args.left, "width": args.width, "height": args.height}
    model_path = MODEL_SEG if args.mode == "seg" else MODEL_DET
    model = load_model(model_path)

    print("Device:", "cuda" if torch.cuda.is_available() else "cpu", " Model loaded:", bool(model))
    capture_and_show(model, monitor, mode=args.mode)


if __name__ == "__main__":
    main()