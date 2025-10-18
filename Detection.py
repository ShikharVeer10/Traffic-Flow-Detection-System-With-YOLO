import argparse
import cv2
try:
    import customtkinter as ctk
except Exception:
    ctk = None
from tkinter import filedialog, Tk

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

def process_image(img):

    label, details = estimate_congestion(img)
    color = (0, 255, 0) 
    if label == 'HIGH':
        color = (0, 0, 255) 
    elif label == 'MODERATE':
        color = (0, 255, 255)  
    cv2.rectangle(img, (10, 10), (130, 110), (0,0,0), -1) 
    cv2.circle(img, (70, 40), 20, (0,0,255) if label=='HIGH' else (50,50,50), -1)
    cv2.circle(img, (70, 70), 20, (0,255,255) if label=='MODERATE' else (50,50,50), -1)
    cv2.circle(img, (70, 100), 20, (0,255,0) if label=='LOW' else (50,50,50), -1)
    cv2.putText(img, f"{label}", (140, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
    cv2.putText(img, details, (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

    try:
        cv2.imshow("Input Image", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except Exception as e:
        out_path = "detection_output.jpg"
        try:
            cv2.imwrite(out_path, img)
            print(f"GUI not available; saved image to {out_path}")
        except Exception:
            print("GUI not available and failed to save image. Error:", e)
    return label, details


def estimate_congestion(img, model: object = None, conf: float = 0.25):
    h, w = img.shape[:2]
    area = h * w
    vehicle_count = 0
    coverage = 0.0

    if model is not None and YOLO is not None:
        try:
            res = model.predict(source=img, imgsz=640, conf=conf)
            r = res[0]
            boxes = []
            for box in r.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                boxes.append((x1, y1, x2, y2))
            vehicle_count = len(boxes)
            if vehicle_count > 0:
                coverage = sum((x2-x1)*(y2-y1) for (x1,y1,x2,y2) in boxes) / area
        except Exception as e:
            print("Model inference failed, falling back to heuristic:", e)

    if vehicle_count == 0:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        edge_density = edges.sum() / 255.0 / area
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


def cli_args():
    p = argparse.ArgumentParser(description='Detect traffic congestion from a single image')
    p.add_argument('--image', help='Path to input image')
    p.add_argument('--out', help='Path to save annotated output (default detection_output.jpg)')
    p.add_argument('--model', help='Path to ultralytics YOLO model (optional)')
    p.add_argument('--no-model', action='store_true', help='Do not load model (force heuristic)')
    return p.parse_args()


def run_from_cli():
    args = cli_args()
    path = args.image
    if not path:
        print('No image path supplied via --image; falling back to interactive mode')
        choice = input('Enter image path (leave empty to open file dialog): ').strip()
        path = choice
        if not path:
            root = Tk(); root.withdraw()
            path = filedialog.askopenfilename(filetypes=[('Image files','*.png;*.jpg;*.jpeg;*.bmp')])
            root.destroy()
            if not path:
                print('No image selected; exiting.')
                return

    from pathlib import Path
    p = Path(path).expanduser().resolve()
    if not p.exists():
        print(f'File not found: {p}'); return

    img = cv2.imread(str(p))
    if img is None:
        print('Failed to read image:', p); return

    model = None
    if args.model and not args.no_model and YOLO is not None:
        try:
            model = YOLO(args.model)
        except Exception as e:
            print('Failed to load model, continuing without model:', e)

    label, details = estimate_congestion(img, model=model)
    label, details = process_image(img)

    out = args.out or 'detection_output.jpg'
    try:
        cv2.imwrite(out, img)
        print('Annotated output saved to', out)
    except Exception as e:
        print('Failed to save output:', e)
    print(f"TRAFFIC_LEVEL={label}")
    print(details)

if ctk is not None:
    class ImageApp(ctk.CTk):
        def __init__(self):
            super().__init__()
            self.title("Image Input")
            self.geometry("300x200")

            label = ctk.CTkLabel(self, text="Traffic Image Loader", font=("Arial", 18))
            label.pack(pady=20)

            load_btn = ctk.CTkButton(self, text="Open Image", command=self.load_image)
            load_btn.pack(pady=10)

            quit_btn = ctk.CTkButton(self, text="Quit", command=self.quit)
            quit_btn.pack(pady=10)

        def load_image(self):
            path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])
            if path:
                img = cv2.imread(path)
                if img is not None:
                    process_image(img)
                else:
                    print("Could not read the selected file.")
else:
    def cli_open_and_process():
        print("customtkinter not installed — running CLI fallback.")
        choice = input("Enter image path (leave empty to open a file dialog): ").strip()
        path = choice
        if not path:
            root = Tk()
            root.withdraw()
            path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])
            root.destroy()

        if not path:
            print("No image selected. Exiting.")
            return

        path = path.strip().strip('"')
        try:
            from pathlib import Path
            p = Path(path).expanduser().resolve()
        except Exception:
            p = path

        if isinstance(p, Path):
            if not p.exists():
                print(f"File not found: {p}")
                return
            img = cv2.imread(str(p))
        else:
            img = cv2.imread(path)

        if img is None:
            print(f"Could not read the selected file: {path}")
            return
        process_image(img)

if __name__ == "__main__":
    if ctk is not None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        app = ImageApp()
        app.mainloop()
    else:
        cli_open_and_process()
