# 🛣️ AI-Based Pothole Detection and Segmentation for Smart Road Monitoring in Lebanon

An end-to-end computer vision system that detects and segments potholes in road images using **YOLOv11 instance segmentation**. Built as a smart road monitoring solution for Lebanon, the project combines a custom-trained deep learning model with a planned web app, interactive map, and GPS tagging to transform raw road images into actionable maintenance data.

---

## 📌 Overview

Lebanese roads suffer from widespread, under-monitored pothole damage. This project tackles the problem with a full computer vision pipeline:

- **Detect** potholes in road images
- **Segment** them at the pixel level (not just bounding boxes)
- **Segment the road surface** as a second class for context
- **Compute severity** via pothole-to-road area ratio
- **Visualize** detections on an interactive map with GPS coordinates

The goal is to turn ordinary photos (eventually crowdsourced) into a live, georeferenced map of road damage that municipalities and citizens can act on.

---

## 🧠 Model

| Property | Value |
|---|---|
| Architecture | YOLOv11-seg (Ultralytics) |
| Training Strategy | Transfer learning from COCO-pretrained weights |
| Dataset | Roboflow Universe — *Potholes and Roads Instance Segmentation* (v5) |
| Training Images | 1,076 |
| Classes | `pothole`, `road` |
| Annotation Type | Polygon masks (pixel-level) |
| Hardware | NVIDIA RTX 5060 Laptop GPU (CUDA 12.8) |
| Framework | PyTorch 2.11 + Ultralytics |

### Training Results (50 epochs, ~13.5 min)

| Class | Box mAP@0.5 | Mask mAP@0.5 | Mask mAP@0.5:0.95 |
|---|---|---|---|
| All | 0.766 | 0.597 | 0.422 |
| Pothole | 0.545 | 0.207 | 0.109 |
| Road | 0.986 | 0.986 | 0.735 |

On real test images, the model detects potholes with up to **81% confidence** and road surfaces with **91% confidence**.

---

## 🏗️ Tech Stack

| Component | Technology |
|---|---|
| Model | YOLOv11-seg (Ultralytics) |
| Deep Learning | PyTorch 2.11 + CUDA 12.8 |
| Backend *(planned)* | FastAPI |
| Frontend *(planned)* | HTML / JavaScript + Leaflet.js |
| Map Tiles *(planned)* | OpenStreetMap |
| Database *(planned)* | SQLite |
| Dataset Source | Roboflow Universe (CC BY 4.0) |

---

## 🔬 Computer Vision Concepts Applied

- Image preprocessing (resize, normalization, BGR→RGB)
- Convolutional Neural Networks
- Feature Pyramid Networks (multi-scale detection)
- Object detection (bounding box regression)
- Instance segmentation (pixel-level masks)
- Transfer learning from COCO
- Data augmentation (mosaic, flips, rotations, scaling)
- Combined loss functions (CIoU + BCE)
- Non-Maximum Suppression
- IoU & mAP evaluation
- Geometric post-processing for severity scoring

---

## 📊 Project Roadmap

| Phase | Description | Status |
|---|---|---|
| 0 | Environment setup | ✅ Done |
| 1 | Sanity test with generic pretrained YOLO | ✅ Done |
| 2 | Dataset download & annotation verification | ✅ Done |
| 3 | Train custom pothole + road segmentation model | ✅ Done |
| 4 | Evaluate model + iterate | 🎯 Next |
| 5 | FastAPI backend (upload → infer → return masks) | ⏳ Planned |
| 6 | Frontend with Leaflet map + dashboard | ⏳ Planned |
| 7 | Demo video, written report, presentation | ⏳ Planned |

---

## 📁 Repository Structure

```
CompVisionFinalProject/
├── phase1_test.py                # Sanity test with generic YOLO
├── download_dataset.py           # Roboflow dataset download
├── verify_dataset.py             # Annotation overlay verification
├── train_pothole.py              # Training pipeline
├── test_my_model.py              # Inference with the trained model
├── gpu_check.py                  # CUDA / GPU diagnostic
├── test.jpg                      # Sample test image
├── my_model_result.jpg           # Example detection output
├── verification_output/          # Verified dataset samples
├── runs/segment/                 # Training outputs (weights, plots, metrics)
└── Potholes-and-Roads-Instance-Segmentation-5/   # Dataset
    ├── data.yaml
    ├── train/
    ├── valid/
    └── test/
```

---

## 🚀 Quick Start

### 1. Set up the environment

```bash
python -m venv .venv
.venv\Scripts\activate              # Windows
# source .venv/bin/activate         # macOS / Linux

pip install ultralytics opencv-python
```

### 2. Install PyTorch with CUDA support

For NVIDIA RTX 50-series (Blackwell) GPUs, use the `cu128` build:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 3. Verify the GPU

```bash
python gpu_check.py
```

### 4. Download the dataset

Add your Roboflow API key to `download_dataset.py`, then:

```bash
python download_dataset.py
```

### 5. Train the model

```bash
python train_pothole.py
```

### 6. Run inference

```bash
python test_my_model.py
```

---

## 📈 Example Results

The same pothole image that produced **zero detections** with the generic pretrained YOLO model produced confident pothole and road segmentations with the custom-trained model:

| Stage | Result |
|---|---|
| Generic YOLO (COCO classes only) | No detections |
| Custom-trained YOLOv11-seg | Pothole: 0.81 · Road: 0.91 |

---

## 🇱🇧 Why Lebanon?

Lebanon-specific pothole datasets are not publicly available, so a multi-country public dataset was used for training. The model is designed to be directly applicable to Lebanese roads, with optional qualitative validation on locally-captured photos. The end product — image upload, severity scoring, and map visualization — is built with municipal and citizen-driven road reporting in mind.

---

## 📜 License

- **Code:** MIT
- **Dataset:** CC BY 4.0 — Roboflow Universe (`pothole-vsmtu/potholes-and-roads-instance-segmentation`, v5)

---

## 🙏 Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv11
- [Roboflow Universe](https://universe.roboflow.com/) for the open dataset
- [OpenStreetMap](https://www.openstreetmap.org/) and [Leaflet.js](https://leafletjs.com/) for free mapping infrastructure
