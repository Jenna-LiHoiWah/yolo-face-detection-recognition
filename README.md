# YOLO Face Detection for Classroom Attendance

Face detection component of a classroom attendance system.

The program detects every face in an image, a folder of images, a video file or a webcam stream
using a pretrained YOLOv8 face model. It draws a bounding box and a confidence score for each
face and saves the annotated results with CSV files for later evaluation.


## Features

- Loads pretrained YOLOv8n-face weights (downloaded automatically on the first run)
- Detects multiple faces per image
- Draws bounding boxes with confidence scores and shows the number of faces found
- Saves the annotated images
- Writes `detections.csv` (one row per face) and `summary.csv` (one row per image)
- Works on a single image, a folder of images, a video file or a live webcam
- Prints overall statistics: faces found, mean, minimum and maximum confidence, speed in FPS
- Optional comparison with hand-counted faces

## Project structure

```
yolo-face-attendance/
├── src/
│   └── yolo_face_detection.py   # detection program
├── images/                      # place the test images here 
├── requirements.txt
└── README.md
```

`weights/` (model file) and `outputs/` (results) are created automatically when the program runs.

## Requirements

- Python
- Packages listed in `requirements.txt`: Ultralytics (YOLO), OpenCV and NumPy
- A webcam is only needed for webcam mode; a GPU is optional

## Usage

Run all commands from the project root.

```bash
# All images in a folder
python src/yolo_face_detection.py --source images/

# One image
python src/yolo_face_detection.py --source images/photo.jpg

# Live webcam (q = quit, s = save the current frame)
python src/yolo_face_detection.py --source webcam

# Video file
python src/yolo_face_detection.py --source video.mp4
```

| Option | Description | Default |
|---|---|---|
| `--source` | Image file, folder of images, video file, or `webcam` (required) | - |
| `--weights` | Path to the YOLO face weights | `weights/yolov8n-face.pt` |
| `--conf` | Confidence threshold between 0 and 1 | `0.25` |
| `--imgsz` | Image size used for inference | `640` |
| `--device` | `cpu` or a GPU index such as `0` | automatic |
| `--output` | Folder for the results | `outputs/` |
| `--counts` | CSV with hand-counted faces (columns `image,true_faces`) | none |
| `--no-show` | Do not open a preview window (webcam and video) | off |
| `--max-frames` | Stop after this many frames (webcam and video) | no limit |

### Comparing with hand-counted faces (optional)

Create a CSV file listing the real number of faces in each image:

```csv
image,true_faces
class1.jpg,12
class2.jpg,9
```

Then run `python src/yolo_face_detection.py --source images/ --counts true_counts.csv`. The
program reports in how many images the detected count equals the true count.

## Output

```
outputs/
├── annotated/            # images with boxes and "Face 0.85" labels
├── detections.csv        # one row per detected face
├── summary.csv           # one row per image
└── detected_video.mp4    # video and webcam mode only
```

`detections.csv`

```csv
image,face_id,x1,y1,x2,y2,confidence
class1.jpg,1,180,57,270,177,0.8471
```

`x1, y1` is the top-left corner and `x2, y2` the bottom-right corner of the box, in pixels.

`summary.csv`

```csv
image,faces_detected,mean_confidence,time_ms
class1.jpg,1,0.8471,122.0
```

## Method

1. Load the pretrained YOLOv8n-face weights with the Ultralytics framework.
2. Resize the image to 640 pixels and run YOLO in a single forward pass.
3. Discard detections with a confidence below the threshold (0.25).
4. For every remaining face, read the box coordinates (x1, y1, x2, y2) and the confidence score.
5. Draw the boxes and labels, then save the annotated image and the CSV results.

The standard `yolov8n.pt` model (trained on the COCO dataset) detects whole persons, not faces,
so a model trained specifically for faces is used.

## Known limitations

- Small, blurred, heavily occluded or side-on faces can be missed.
- The confidence threshold is a trade-off: a lower value finds more faces but gives more false
  detections.
- The nano model is fast but less accurate than larger YOLO face models. A larger model can be
  used with `--weights`.
