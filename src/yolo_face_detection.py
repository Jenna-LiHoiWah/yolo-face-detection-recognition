#!/usr/bin/env python3
"""
ICT 3209Y Computer Vision and Applications - Task 3 (Face Detection using YOLO).

The program loads a pretrained YOLOv8 face model, detects every face in an image,
a folder of images, a video file or a webcam stream, draws a bounding box and a
confidence score for each face, and saves the annotated results together with
CSV files that can be used for the evaluation.

Examples (run from the project root):
    python src/yolo_face_detection.py --source images/
    python src/yolo_face_detection.py --source images/photo.jpg
    python src/yolo_face_detection.py --source webcam
    python src/yolo_face_detection.py --source images/ --counts true_counts.csv
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from ultralytics import YOLO

LOGGER = logging.getLogger("yolo_face_detection")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WEIGHTS_URL = "https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8n-face.pt"
DEFAULT_WEIGHTS = PROJECT_ROOT / "weights" / "yolov8n-face.pt"
DEFAULT_OUTPUT = PROJECT_ROOT / "outputs"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
MIN_IMAGES_REQUIRED = 20  

BOX_COLOUR = (0, 200, 0)
LABEL_TEXT_COLOUR = (0, 0, 0)
BANNER_TEXT_COLOUR = (0, 0, 255)


@dataclass(frozen=True)
class Detection:
    """One detected face: bounding-box corners in pixels and the model's confidence."""

    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float


class FaceDetector:
    """Thin wrapper around a pretrained YOLO face model."""

    def __init__(self, weights: Path, conf: float = 0.25, imgsz: int = 640,
                 device: Optional[str] = None) -> None:
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.model = YOLO(str(weights))

    def warm_up(self) -> None:
        """Run one dummy inference so start-up cost is not included in the timings."""
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model.predict(dummy, imgsz=self.imgsz, device=self.device, verbose=False)

    def detect(self, image: np.ndarray) -> list[Detection]:
        """Detect all faces in a BGR image (as returned by OpenCV)."""
        result = self.model.predict(image, conf=self.conf, imgsz=self.imgsz,
                                    device=self.device, verbose=False)[0]
        if result.boxes is None or len(result.boxes) == 0:
            return []
        boxes = result.boxes.xyxy.cpu().numpy()
        scores = result.boxes.conf.cpu().numpy()
        return [Detection(int(x1), int(y1), int(x2), int(y2), float(score))
                for (x1, y1, x2, y2), score in zip(boxes, scores)]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def ensure_weights(path: Path) -> Path:
    """Return the weights file, downloading the default pretrained model if needed."""
    if path.exists():
        return path
    if path != DEFAULT_WEIGHTS:
        sys.exit(f"Weights file not found: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Downloading pretrained weights to %s ...", path)
    try:
        urllib.request.urlretrieve(WEIGHTS_URL, path)
    except OSError as exc:
        sys.exit(f"Could not download the weights ({exc}). "
                 f"Download them manually from {WEIGHTS_URL} and save them as {path}.")
    return path


def draw_detections(image: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy of the image with a box and 'Face 0.93' label for each detection."""
    output = image.copy()
    height, width = output.shape[:2]
    thickness = max(2, round(min(height, width) / 300))
    font_scale = max(0.5, min(height, width) / 900)
    font = cv2.FONT_HERSHEY_SIMPLEX

    for det in detections:
        cv2.rectangle(output, (det.x1, det.y1), (det.x2, det.y2), BOX_COLOUR, thickness)
        label = f"Face {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, 1)
        top = max(det.y1 - text_h - baseline - 4, 0)
        cv2.rectangle(output, (det.x1, top),
                      (det.x1 + text_w + 6, top + text_h + baseline + 4), BOX_COLOUR, -1)
        cv2.putText(output, label, (det.x1 + 3, top + text_h + 1), font, font_scale,
                    LABEL_TEXT_COLOUR, 1, cv2.LINE_AA)

    banner = f"Faces detected: {len(detections)}"
    (banner_w, banner_h), banner_base = cv2.getTextSize(banner, font, font_scale, 2)
    cv2.rectangle(output, (5, 5), (15 + banner_w, 15 + banner_h + banner_base),
                  (255, 255, 255), -1)
    cv2.putText(output, banner, (10, 10 + banner_h), font, font_scale,
                BANNER_TEXT_COLOUR, 2, cv2.LINE_AA)
    return output


def list_images(source: Path) -> list[Path]:
    """Return the image files to process (a single file or every image in a folder)."""
    if source.is_file():
        return [source]
    if source.is_dir():
        return sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS)
    sys.exit(f"Source not found: {source}")


def read_true_counts(path: Path) -> dict[str, int]:
    """Read hand-counted faces from a CSV with the columns: image, true_faces."""
    with open(path, newline="") as handle:
        return {row["image"].strip(): int(row["true_faces"]) for row in csv.DictReader(handle)}


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


# --------------------------------------------------------------------------- #
# Image mode
# --------------------------------------------------------------------------- #
def run_on_images(detector: FaceDetector, files: list[Path], output_dir: Path,
                  true_counts: dict[str, int]) -> None:
    """Detect faces in each image, save annotated copies and write the CSV results."""
    annotated_dir = output_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    detector.warm_up()

    detection_rows: list[list] = []
    summary_rows: list[list] = []

    for index, file in enumerate(files, start=1):
        image = cv2.imread(str(file))
        if image is None:
            LOGGER.warning("Skipping %s (could not be read as an image)", file.name)
            continue

        start = time.perf_counter()
        detections = detector.detect(image)
        elapsed_ms = (time.perf_counter() - start) * 1000

        cv2.imwrite(str(annotated_dir / f"{file.stem}_detected.jpg"),
                    draw_detections(image, detections))

        for face_id, det in enumerate(detections, start=1):
            detection_rows.append([file.name, face_id, det.x1, det.y1, det.x2, det.y2,
                                   f"{det.confidence:.4f}"])
        mean_conf = float(np.mean([d.confidence for d in detections])) if detections else 0.0
        row = [file.name, len(detections), f"{mean_conf:.4f}", f"{elapsed_ms:.1f}"]
        if true_counts:
            row.append(true_counts.get(file.name, ""))
        summary_rows.append(row)
        LOGGER.info("[%d/%d] %s: %d face(s), %.0f ms",
                    index, len(files), file.name, len(detections), elapsed_ms)

    write_csv(output_dir / "detections.csv",
              ["image", "face_id", "x1", "y1", "x2", "y2", "confidence"], detection_rows)
    summary_header = ["image", "faces_detected", "mean_confidence", "time_ms"]
    if true_counts:
        summary_header.append("true_faces")
    write_csv(output_dir / "summary.csv", summary_header, summary_rows)

    log_image_summary(summary_rows, detection_rows, bool(true_counts))
    LOGGER.info("Annotated images : %s", annotated_dir)
    LOGGER.info("Detections CSV   : %s", output_dir / "detections.csv")
    LOGGER.info("Summary CSV      : %s", output_dir / "summary.csv")


def log_image_summary(summary_rows: list[list], detection_rows: list[list],
                      has_true_counts: bool) -> None:
    """Print overall statistics for an image run."""
    images = len(summary_rows)
    confidences = [float(row[6]) for row in detection_rows]
    times = [float(row[3]) for row in summary_rows]

    LOGGER.info("")
    LOGGER.info("=== Summary ===")
    LOGGER.info("Images processed        : %d", images)
    LOGGER.info("Images with >=1 face    : %d", sum(1 for r in summary_rows if r[1] > 0))
    LOGGER.info("Total faces detected    : %d", sum(r[1] for r in summary_rows))
    if confidences:
        LOGGER.info("Mean confidence         : %.3f", np.mean(confidences))
        LOGGER.info("Min / max confidence    : %.3f / %.3f", min(confidences), max(confidences))
    if times:
        LOGGER.info("Mean time per image     : %.1f ms (%.1f FPS)",
                    np.mean(times), 1000 / np.mean(times))
    if has_true_counts:
        pairs = [(r[1], int(r[4])) for r in summary_rows if r[4] != ""]
        if pairs:
            exact = sum(1 for detected, true in pairs if detected == true)
            error = np.mean([abs(detected - true) for detected, true in pairs])
            LOGGER.info("Count equals true count : %d/%d images (mean absolute error %.2f)",
                        exact, len(pairs), error)
    if images < MIN_IMAGES_REQUIRED:
        LOGGER.info("Note: the assignment requires at least %d images; %d processed.",
                    MIN_IMAGES_REQUIRED, images)
    LOGGER.info("")


# --------------------------------------------------------------------------- #
# Video / webcam mode
# --------------------------------------------------------------------------- #
def run_on_video(detector: FaceDetector, source: str, output_dir: Path,
                 show_window: bool, max_frames: int) -> None:
    """Detect faces frame by frame in a webcam stream or a video file."""
    capture = cv2.VideoCapture(0 if source == "webcam" else source)
    if not capture.isOpened():
        sys.exit("Could not open the webcam or video source.")

    output_dir.mkdir(parents=True, exist_ok=True)
    snapshot_dir = output_dir / "annotated"
    snapshot_dir.mkdir(exist_ok=True)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(output_dir / "detected_video.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             capture.get(cv2.CAP_PROP_FPS) or 20.0, (width, height))

    detector.warm_up()
    if show_window:
        LOGGER.info("Running. Press 'q' to quit or 's' to save the current frame.")
    frames, total_faces, frame_times = 0, 0, []

    while True:
        ok, frame = capture.read()
        if not ok:
            break
        start = time.perf_counter()
        detections = detector.detect(frame)
        elapsed = time.perf_counter() - start
        frame_times.append(elapsed)
        total_faces += len(detections)
        frames += 1

        annotated = draw_detections(frame, detections)
        cv2.putText(annotated, f"{1 / elapsed:.1f} FPS", (10, height - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BANNER_TEXT_COLOUR, 2, cv2.LINE_AA)
        writer.write(annotated)

        if show_window:
            cv2.imshow("YOLO Face Detection (q = quit, s = save frame)", annotated)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s"):
                cv2.imwrite(str(snapshot_dir / f"frame_{frames:05d}_detected.jpg"), annotated)
        if max_frames and frames >= max_frames:
            break

    capture.release()
    writer.release()
    if show_window:
        cv2.destroyAllWindows()

    if frame_times:
        LOGGER.info("Frames processed: %d, faces detected in total: %d", frames, total_faces)
        LOGGER.info("Mean time per frame: %.1f ms (%.1f FPS)",
                    np.mean(frame_times) * 1000, 1 / np.mean(frame_times))
    LOGGER.info("Saved video: %s", output_dir / "detected_video.mp4")


# --------------------------------------------------------------------------- #
# Command line
# --------------------------------------------------------------------------- #
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect faces with a pretrained YOLOv8 face model.")
    parser.add_argument("--source", required=True,
                        help="image file, folder of images, video file, or 'webcam'")
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS,
                        help="path to the YOLO face weights (default: weights/yolov8n-face.pt, "
                             "downloaded automatically)")
    parser.add_argument("--conf", type=float, default=0.25,
                        help="confidence threshold between 0 and 1 (default: 0.25)")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="image size used for inference (default: 640)")
    parser.add_argument("--device", default=None,
                        help="'cpu' or a GPU index such as '0' (default: automatic)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT,
                        help="folder for the results (default: outputs/)")
    parser.add_argument("--counts", type=Path, default=None,
                        help="optional CSV (columns: image, true_faces) of hand-counted faces")
    parser.add_argument("--no-show", action="store_true",
                        help="do not open a preview window in webcam/video mode")
    parser.add_argument("--max-frames", type=int, default=0,
                        help="stop after this many frames in webcam/video mode (0 = no limit)")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parse_args(argv)
    if not 0 <= args.conf <= 1:
        sys.exit("--conf must be between 0 and 1")

    detector = FaceDetector(ensure_weights(args.weights), args.conf, args.imgsz, args.device)

    if args.source == "webcam" or Path(args.source).suffix.lower() in VIDEO_EXTENSIONS:
        run_on_video(detector, args.source, args.output, not args.no_show, args.max_frames)
        return

    files = list_images(Path(args.source))
    if not files:
        sys.exit("No images found in the source folder.")
    true_counts = read_true_counts(args.counts) if args.counts else {}
    run_on_images(detector, files, args.output, true_counts)


if __name__ == "__main__":
    main()
