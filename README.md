# Smart PPE Compliance Monitoring System

An AI-powered prototype for detecting Personal Protective Equipment (PPE) in construction environments using custom-trained YOLO26 and computer vision.

## Project Overview

This project uses object detection and multi-object tracking to identify workers and PPE items, monitor potential missing-PPE conditions, and generate violation reports.

## Features

- Custom YOLO26 model training.
- Construction PPE dataset inspection and validation.
- Image and video object detection.
- Real-time webcam detection.
- Worker tracking using ByteTrack.
- PPE detection and worker association.
- Three-state PPE assessment: DETECTED, POTENTIAL VIOLATION, UNKNOWN.
- Persistent potential violation logging to CSV.
- Annotated video output.

## Technology Stack

- Python 3.12
- PyTorch
- Ultralytics YOLO26
- OpenCV
- ByteTrack
- Pandas

## Dataset

Construction-PPE dataset with 12 classes:

helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest.

Dataset configuration: `data/ppe.yaml`

The dataset is not included in this repository. Refer to the dataset's original source and license before downloading or using it.

## Model Evaluation

Validation results from 200 images:

| Metric | Score |
|---|---:|
| Precision | 0.8733 |
| Recall | 0.6749 |
| mAP50 | 0.7469 |
| mAP50-95 | 0.5315 |

The model has weaker performance on the `no_goggle` class. Results should be interpreted with this limitation in mind.

## Project Structure

```text
ObjectDetection/
├── data/
│   └── ppe.yaml
├── src/
│   ├── train_ppe.py
│   ├── evaluate_ppe.py
│   ├── ppe_compliance.py
│   ├── video_ppe_monitor.py
│   ├── violation_logger.py
│   ├── realtime_tracking.py
│   └── ...
├── .gitignore
├── README.md
└── requirements.txt
```

## Limitations

This is an experimental prototype, not a certified workplace safety system. Detection and worker-to-PPE association use heuristic methods and may produce false positives or false negatives. Human verification is required.

## License

Dataset licensing and attribution requirements must be respected. Project code licensing will be specified separately.
