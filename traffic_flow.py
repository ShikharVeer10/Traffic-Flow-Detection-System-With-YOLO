
from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from typing import Dict, Tuple, Optional
from pathlib import Path

import cv2
import numpy as np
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


class CentroidTracker:
    def __init__(self, max_disappeared=30):
        self.next_id = 0
        self.objects: Dict[int, Tuple[int, int]] = {}
        self.disappeared: Dict[int, int] = {}
        self.max_disappeared = max_disappeared

    def update(self, rects):
        input_centroids = []
        for (x1, y1, x2, y2) in rects:
            cX = int((x1 + x2) / 2.0)
            cY = int((y1 + y2) / 2.0)
            input_centroids.append((cX, cY))

        if len(self.objects) == 0:
            for c in input_centroids:
                self.objects[self.next_id] = c
                self.disappeared[self.next_id] = 0
                self.next_id += 1
            return self.objects

        object_ids = list(self.objects.keys())
        object_centroids = list(self.objects.values())

        D = np.zeros((len(object_centroids), len(input_centroids)), dtype=np.float32)
        for i, oc in enumerate(object_centroids):
            for j, ic in enumerate(input_centroids):
                D[i, j] = np.linalg.norm(np.array(oc) - np.array(ic))

        rows = D.min(axis=1).argsort()
        cols = D.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for (r, c) in zip(rows, cols):
            if r in used_rows or c in used_cols:
                continue
            if D[r, c] > 50:  
                continue
            object_id = object_ids[r]
            self.objects[object_id] = input_centroids[c]
            self.disappeared[object_id] = 0
            used_rows.add(r)
            used_cols.add(c)

        unused_rows = set(range(0, D.shape[0])) - used_rows
        for r in unused_rows:
            object_id = object_ids[r]
            self.disappeared[object_id] += 1
            if self.disappeared[object_id] > self.max_disappeared:
                del self.objects[object_id]
                del self.disappeared[object_id]

        unused_cols = set(range(0, D.shape[1])) - used_cols
        for c in unused_cols:
            self.objects[self.next_id] = input_centroids[c]
            self.disappeared[self.next_id] = 0
            self.next_id += 1

        return self.objects


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=False, help="Path to ultralytics YOLO model (.pt). Not required when --no-model is set")
    p.add_argument("--source", required=True, help="Path to image/video, 'camera' or 'screen'")
    p.add_argument("--out", default=None, help="Output file (image or video)")
    p.add_argument("--top", type=int, default=0)
    p.add_argument("--left", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--line", nargs=4, type=int, default=None,
                   help="Optional counting line x1 y1 x2 y2 (defaults to horizontal center)")
    p.add_argument("--vehicle-only", action="store_true",
                   help="Restrict detection to common vehicle classes (car, bus, truck, motorcycle)")
    p.add_argument("--config", default=None, help="Path to JSON config file with parameters (overrides missing CLI args)")
    p.add_argument("--no-model", action="store_true", help="Do not load a YOLO model; mark every frame as traffic detected")
    return p.parse_args(argv)


def load_config_file(path: str) -> dict:
    import json
    try:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        print(f"Failed to load config {path}: {e}")
        return {}


def run_detection(args):
    model = None
    device = "cpu"
    if not args.no_model:
        if not args.model:
            print("Warning: --model not provided. Use --no-model to run without a model.")
        else:
            if YOLO is None:
                print("ultralytics not installed. Use --no-model to run without a model or install ultralytics.")
            else:
                try:
                    model = YOLO(args.model)
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    print("Using device:", device)
                except Exception as e:
                    print(f"Failed to load model {args.model}: {e}")
                    model = None

    cap = None
    use_mss = False
    writer = None

    if args.source.lower() == "screen":
        if not HAS_MSS:
            print("mss not available, falling back to camera")
        else:
            use_mss = True
    elif args.source.lower() == "camera":
        cap = cv2.VideoCapture(0)
    elif args.source.lower().endswith(('.mp4', '.avi', '.mov')):
        cap = cv2.VideoCapture(args.source)
    else:
        src_path = Path(args.source)
        if not src_path.exists():
            print(f"Source '{args.source}' not found. Provide a valid image file path, a video, 'camera', or 'screen'.")
            return
        image = cv2.imread(str(src_path))
        if image is None:
            print(f"Could not read image file: {args.source}")
            return

    if cap is not None and not cap.isOpened():
        print("Failed to open camera or video, falling back to single image demo")
        cap = None

    # output writer
    if args.out is not None and cap is not None:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter(args.out, fourcc, fps, (w, h))

    tracker = CentroidTracker()
    counts = 0
    prev_positions = {}  
    counted_ids = set()

    def estimate_congestion(frame, boxes=None):
        h, w = frame.shape[:2]
        area = h * w
        vehicle_count = 0
        coverage = 0.0

        if boxes is not None and len(boxes) > 0:
            vehicle_count = len(boxes)
            coverage = sum((x2 - x1) * (y2 - y1) for (x1, y1, x2, y2) in boxes) / float(area)

        if vehicle_count == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 100, 200)
            edge_density = edges.sum() / 255.0 / float(area)
            _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            big_contours = [c for c in contours if cv2.contourArea(c) > 500]
            vehicle_count = len(big_contours)
            coverage = edge_density

        if vehicle_count >= 20 or coverage > 0.25:
            label = "HIGH"
        elif vehicle_count >= 8 or coverage > 0.08:
            label = "MODERATE"
        else:
            label = "LOW"

        details = f"count={vehicle_count}, coverage={coverage:.3f}"
        return label, details

    def process_frame(frame):
        nonlocal counts
        boxes = []
        if model is not None:
            res = model.predict(source=frame, device=device, imgsz=640, conf=args.conf)
            r = res[0]
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                if args.vehicle_only:
                    names = getattr(r, 'names', None)
                    if names is not None:
                        cls_name = names.get(cls, str(cls))
                    else:
                        cls_name = str(cls)
                    if cls_name.lower() not in ('car', 'truck', 'bus', 'motorcycle'):
                        continue
                boxes.append((x1, y1, x2, y2))
        else:
            h, w = frame.shape[:2]
            cv2.putText(frame, "TRAFFIC DETECTED", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,255), 4)
            boxes.append((int(w*0.1), int(h*0.5), int(w*0.9), int(h*0.95)))

        objects = tracker.update(boxes)

        for oid, centroid in objects.items():
            cv2.putText(frame, f"ID {oid}", (centroid[0] - 10, centroid[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 2)
            cv2.circle(frame, centroid, 4, (0,255,0), -1)

        for (x1, y1, x2, y2) in boxes:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255,0,0), 2)

        h = frame.shape[0]
        if args.line:
            x1_l, y1_l, x2_l, y2_l = args.line
            cv2.line(frame, (x1_l, y1_l), (x2_l, y2_l), (0, 0, 255), 2)
            line_y = None
        else:
            line_y = h // 2
            cv2.line(frame, (0, line_y), (frame.shape[1], line_y), (0, 0, 255), 2)

        for oid, centroid in objects.items():
            prev = prev_positions.get(oid)
            if line_y is not None and prev is not None:
                if prev[1] < line_y and centroid[1] >= line_y and oid not in counted_ids:
                    counts += 1
                    counted_ids.add(oid)
                elif prev[1] > line_y and centroid[1] <= line_y and oid not in counted_ids:
                    counts += 1
                    counted_ids.add(oid)
            prev_positions[oid] = centroid

        cv2.putText(frame, f"Counts: {counts}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,255), 2)
        try:
            label, details = estimate_congestion(frame, boxes=boxes)
        except Exception:
            label, details = ("LOW", "count=0, coverage=0.000")

        color = (0, 255, 0)  
        if label == 'HIGH':
            color = (0, 0, 255)
        elif label == 'MODERATE':
            color = (0, 255, 255)

        cv2.rectangle(frame, (10, 40), (160, 140), (0,0,0), -1)
        cv2.circle(frame, (40, 70), 15, (0,0,255) if label=='HIGH' else (50,50,50), -1)
        cv2.circle(frame, (40, 100), 15, (0,255,255) if label=='MODERATE' else (50,50,50), -1)
        cv2.circle(frame, (40, 130), 15, (0,255,0) if label=='LOW' else (50,50,50), -1)
        cv2.putText(frame, f"{label}", (70, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        cv2.putText(frame, details, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

        try:
            h, w = frame.shape[:2]
            grid_rows = 4
            grid_cols = 4
            cell_h = max(1, h // grid_rows)
            cell_w = max(1, w // grid_cols)
            cell_counts = [[0 for _ in range(grid_cols)] for __ in range(grid_rows)]

            for (x1, y1, x2, y2) in boxes:
                cX = int((x1 + x2) / 2.0)
                cY = int((y1 + y2) / 2.0)
                r = min(grid_rows - 1, cY // cell_h)
                c = min(grid_cols - 1, cX // cell_w)
                cell_counts[r][c] += 1

            if sum(sum(row) for row in cell_counts) == 0:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                _, th = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
                contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt in contours:
                    if cv2.contourArea(cnt) < 500:
                        continue
                    x, y, cw, ch = cv2.boundingRect(cnt)
                    cX = x + cw // 2
                    cY = y + ch // 2
                    r = min(grid_rows - 1, cY // cell_h)
                    c = min(grid_cols - 1, cX // cell_w)
                    cell_counts[r][c] += 1

            max_count = max(1, max(max(row) for row in cell_counts))
            overlay = frame.copy()
            for r in range(grid_rows):
                for c in range(grid_cols):
                    cnt = cell_counts[r][c]
                    if cnt == 0:
                        continue
                    norm = cnt / float(max_count)
                    if norm > 0.66:
                        col = (0, 0, 255)
                    elif norm > 0.33:
                        col = (0, 255, 255)
                    else:
                        col = (0, 255, 0)
                    x0 = c * cell_w
                    y0 = r * cell_h
                    x1 = min(w, x0 + cell_w)
                    y1 = min(h, y0 + cell_h)
                    cv2.rectangle(overlay, (x0, y0), (x1, y1), col, -1)

            alpha = 0.25
            cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
            for r in range(1, grid_rows):
                cv2.line(frame, (0, r * cell_h), (w, r * cell_h), (255, 255, 255), 1)
            for c in range(1, grid_cols):
                cv2.line(frame, (c * cell_w, 0), (c * cell_w, h), (255, 255, 255), 1)
        except Exception:
            pass

        return frame

    if cap is None:
        frame = image.copy()
        out = process_frame(frame)
        if args.out:
            cv2.imwrite(args.out, out)
            print("Wrote:", args.out)
        else:
            cv2.imshow("Output", out)
            cv2.waitKey(0)
        return
    try:
        if use_mss:
            with mss.mss() as sct:
                monitor = {"top": args.top, "left": args.left, "width": args.width, "height": args.height}
                while True:
                    sct_img = sct.grab(monitor)
                    frame = np.array(sct_img)
                    if frame.shape[2] == 4:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
                    out = process_frame(frame)
                    if writer:
                        writer.write(out)
                    cv2.imshow("Traffic", out)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
        else:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                out = process_frame(frame)
                if writer:
                    writer.write(out)
                cv2.imshow("Traffic", out)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
    finally:
        if cap is not None:
            cap.release()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()


def main(argv=None):
    args = parse_args(argv)
    if getattr(args, 'config', None):
        cfg = load_config_file(args.config)
        for key, val in cfg.items():
            if not hasattr(args, key):
                continue
            current = getattr(args, key)
            if current is None or (isinstance(current, (str, list)) and current == []):
                setattr(args, key, val)

    run_detection(args)


if __name__ == "__main__":
    main()
