from typing import Dict, Optional
import sys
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

MODEL_PATH = r"E:\Study\VS_CODE_STUFF\PROJECTS\DLProject\crosswalkseg_v11n.pt"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model: Optional[object] = None
if YOLO is not None:
    try:
        model = YOLO(MODEL_PATH)
    except Exception as e:
        print(f"Warning: failed to load model at {MODEL_PATH}: {e}")
        model = None


def yoloprocess(img: np.ndarray) -> Dict:
    if model is None:
        return {"img": img, "framename": "Segmentation"}
    results = model.predict(source=img, device=device, imgsz=416, show_boxes=False)
    if not results:
        return {"img": img, "framename": "Segmentation"}
    result = results[0]
    if getattr(result, "masks", None) is None:
        return {"img": result.plot(boxes=False), "framename": "Segmentation"}

    masks = result.masks.data
    n = masks.shape[0]
    mask = masks[0].cpu().numpy().astype(float)
    for i in range(1, n):
        mask += masks[i].cpu().numpy().astype(float)
    binary_mask = (mask > 0.5).astype(np.uint8)
    mask_resized = cv2.resize(binary_mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    plotted = result.plot(boxes=False)
    return {"img": plotted, "framename": "Segmentation", "mask": mask_resized}


def _detect_headless() -> bool:
    try:
        cv2.namedWindow("__seg_test__", cv2.WINDOW_NORMAL)
        cv2.imshow("__seg_test__", np.zeros((2, 2, 3), dtype=np.uint8))
        cv2.waitKey(1)
        cv2.destroyWindow("__seg_test__")
        return False
    except Exception:
        return True

HEADLESS = _detect_headless()

def display_or_save(window_name: str, img: np.ndarray, frame_idx: int, save_path: str = "segmenter_last.jpg") -> int:

    if not HEADLESS:
        try:
            cv2.imshow(window_name, img)
            return cv2.waitKey(1)
        except Exception:
            print("OpenCV imshow failed; switching to headless mode and saving frames to disk.")

    if frame_idx % 30 == 0:
        try:
            cv2.imwrite(save_path, img)
        except Exception as e:
            print("Failed to write fallback image:", e)
    return -1


def main() -> None:
    print("Segmenter target device:", device)
    if HEADLESS:
        print("Running in headless mode: OpenCV GUI unavailable. Frames will be saved to disk periodically.")

    frame_idx = 0

    if HAS_MSS:
        MONITOR = {"top": 100, "left": 150, "width": 800, "height": 600}
        with mss.mss() as sct:
            while True:
                sct_img = sct.grab(MONITOR)
                img = np.array(sct_img)
                if img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
                extra = yoloprocess(img)
                k = display_or_save(extra.get("framename", "Segmentation"), extra["img"], frame_idx)
                frame_idx += 1
                if k != -1 and (k & 0xFF) == ord("q"):
                    break
        if not HEADLESS:
            cv2.destroyAllWindows()
        return

    print("mss not available attempting webcam. Install mss for screen capture: pip install mss")
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to read from webcam")
                    break
                extra = yoloprocess(frame)
                k = display_or_save(extra.get("framename", "Segmentation"), extra["img"], frame_idx)
                frame_idx += 1
                if k != -1 and (k & 0xFF) == ord("q"):
                    break
        finally:
            cap.release()
            if not HEADLESS:
                cv2.destroyAllWindows()
        return

    print("Webcam not available. Running single-frame demo and saving output to 'segmenter_output.jpg'.")
    h, w = 600, 800
    demo_img = np.full((h, w, 3), 255, dtype=np.uint8)
    demo_extra = yoloprocess(demo_img)
    out_img = demo_extra.get("img", demo_img)
    out_name = "segmenter_output.jpg"
    try:
        cv2.imwrite(out_name, out_img)
        print(f"Wrote demo output to: {out_name}")
    except Exception as e:
        print("Failed to write demo output:", e)


if __name__ == "__main__":
    main()