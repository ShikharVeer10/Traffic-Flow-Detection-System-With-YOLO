from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import cv2

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None


def parse_csv(csv_path: Path, images_root: Path) -> Tuple[Dict[Path, List[Tuple[int, int, int, int, str]]], List[str]]:
    annotations: Dict[Path, List[Tuple[int, int, int, int, str]]] = defaultdict(list)
    class_set = []

    with csv_path.open(newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        first = next(reader)
        headers = None
        if any(h.lower() in ("image_path","xmin","ymin","xmax","ymax","class") for h in first):
            headers = [h.lower() for h in first]
        else:
            row = first
            if len(row) < 6:
                raise ValueError("CSV must have columns: image_path,xmin,ymin,xmax,ymax,class")
            image_rel = row[0]
            xmin, ymin, xmax, ymax = map(float, row[1:5])
            cls = row[5]
            img_path = (images_root / image_rel).resolve()
            annotations[img_path].append((int(xmin), int(ymin), int(xmax), int(ymax), cls))
        for row in reader:
            if headers:
                d = dict(zip(headers, row))
                image_rel = d.get('image_path') or d.get('filename') or d.get('file')
                xmin = float(d.get('xmin'))
                ymin = float(d.get('ymin'))
                xmax = float(d.get('xmax'))
                ymax = float(d.get('ymax'))
                cls = d.get('class')
            else:
                image_rel = row[0]
                xmin, ymin, xmax, ymax = map(float, row[1:5])
                cls = row[5]

            img_path = (images_root / image_rel).resolve()
            if cls not in class_set:
                class_set.append(cls)
            annotations[img_path].append((int(xmin), int(ymin), int(xmax), int(ymax), cls))

    return annotations, class_set


def xyxy_to_yolo(box: Tuple[int, int, int, int], img_w: int, img_h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = box
    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return x_center, y_center, w, h


def prepare_dataset(annotations: Dict[Path, List[Tuple[int,int,int,int,str]]], class_names: List[str], output_dir: Path, val_split: float=0.2):
    images_train = output_dir / 'images' / 'train'
    images_val = output_dir / 'images' / 'val'
    labels_train = output_dir / 'labels' / 'train'
    labels_val = output_dir / 'labels' / 'val'
    for p in (images_train, images_val, labels_train, labels_val):
        p.mkdir(parents=True, exist_ok=True)

    img_paths = list(annotations.keys())
    random.shuffle(img_paths)
    n_val = max(1, int(len(img_paths) * val_split))
    val_paths = set(img_paths[:n_val])

    for img_path in img_paths:
        dest_img_dir = images_val if img_path in val_paths else images_train
        dest_label_dir = labels_val if img_path in val_paths else labels_train

        if not img_path.exists():
            print(f"Warning: image {img_path} not found, skipping")
            continue
        dest_img = dest_img_dir / img_path.name
        shutil.copy2(img_path, dest_img)
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"Warning: failed to read {img_path}, skipping")
            continue
        h, w = img.shape[:2]

        lbl_file = dest_label_dir / (img_path.stem + '.txt')
        with lbl_file.open('w', encoding='utf-8') as f:
            for (xmin, ymin, xmax, ymax, cls) in annotations[img_path]:
                cls_id = class_names.index(cls)
                xc, yc, bw, bh = xyxy_to_yolo((xmin, ymin, xmax, ymax), w, h)
                xc = max(0.0, min(1.0, xc))
                yc = max(0.0, min(1.0, yc))
                bw = max(0.0, min(1.0, bw))
                bh = max(0.0, min(1.0, bh))
                f.write(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")

    data_yaml = output_dir / 'data.yaml'
    data = {
        'names': class_names,
        'nc': len(class_names),
        'train': str((output_dir / 'images' / 'train').resolve()),
        'val': str((output_dir / 'images' / 'val').resolve()),
    }
    with data_yaml.open('w', encoding='utf-8') as f:
        yaml_text = json.dumps(data, indent=2)
        f.write('names:\n')
        for i, name in enumerate(class_names):
            f.write(f"  {i}: '{name}'\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"train: '{data['train']}'\n")
        f.write(f"val: '{data['val']}'\n")

    return data_yaml


def train(csv_path: Path, images_root: Path, output_dir: Path, model: str='yolov8n.pt', epochs: int=50, batch: int=16, val_split: float=0.2):
    annotations, class_names = parse_csv(csv_path, images_root)
    if len(annotations) == 0:
        raise RuntimeError('No annotations found in CSV')

    print(f"Found {len(annotations)} images and {len(class_names)} classes")

    dataset_dir = output_dir / 'yolov8_dataset'
    dataset_dir.mkdir(parents=True, exist_ok=True)
    data_yaml = prepare_dataset(annotations, class_names, dataset_dir, val_split=val_split)

    if YOLO is None:
        print('ultralytics not installed. Install with: pip install ultralytics')
        return

    print('Starting training with data:', data_yaml)
    y = YOLO(model)
    y.train(data=str(data_yaml), epochs=epochs, batch=batch)


def parse_args():
    p = argparse.ArgumentParser(description='Train YOLOv8 from CSV annotations')
    p.add_argument('--csv', required=True, help='Path to CSV annotations')
    p.add_argument('--images-root', required=True, help='Root folder for images (paths in CSV are relative to this)')
    p.add_argument('--output-dir', default='training_output', help='Where to write dataset and training outputs')
    p.add_argument('--model', default='yolov8n.pt', help='Base model to train/transfer from')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--val-split', type=float, default=0.2)
    return p.parse_args()


def main():
    args = parse_args()
    train(Path(args.csv), Path(args.images_root), Path(args.output_dir), model=args.model, epochs=args.epochs, batch=args.batch, val_split=args.val_split)


if __name__ == '__main__':
    main()
