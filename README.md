# Marine-Pollution-Detection
This project implements a comprehensive deep learning pipeline for detecting and classifying marine pollution, specifically solid waste in water and oil spills.

# Features:
Image Classification: Uses ResNet-50 and CSPResNet-50 models to classify images as containing liquid (oil) or solid waste

Object Detection: Implements YOLOv8 for detecting and localizing solid waste objects in images

Segmentation: Utilizes YOLOv8 segmentation for precise oil spill detection and outlining

Multi-model Pipeline: Combines classification with specialized detection/segmentation models for accurate pollution identification

# Installation
Prerequisites
Python 3.7+

CUDA-capable GPU (recommended)

16GB+ RAM

# Required Libraries:
torch torchvision torchaudio
ultralytics
timm
scikit-learn
seaborn
matplotlib
Pillow
pyyaml

# Dataset Structure:
Organize your datasets in the following structure:
datasets/
├── waste_in_water.v1i.yolov8/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
├── oil_detection.v1i.yolov8/
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   ├── valid/
│   │   ├── images/
│   │   └── labels/
│   └── test/
│       ├── images/
│       └── labels/
└── YOLO_dataset/
    ├── data.yaml
    ├── train/
    │   ├── images/
    │   └── labels/
    ├── valid/
    │   ├── images/
    │   └── labels/
    └── test/
        ├── images/
        └── labels/
        Usage
        
# Training the Classification Models:
Run the ResNet or CSPNet training cells in the notebook:
For ResNet training:
Run the cell under RESNET markdown.

For CSPNet training:
Run the cell under CSP markdown.

# Training YOLO Models:
For segmentation model (oil spills):
model = YOLO('yolov8n-seg.pt')
model.train(
    data="path/to/dataset/data.yaml",
    imgsz=224,
    batch=16,
    epochs=15,
    device="cuda"
)

For detection model (solid waste):
model = YOLO('yolov8n.pt')
model.train(
    data="path/to/dataset/data.yaml",
    epochs=15,
    batch=16,
    imgsz=224,
    device="cuda"
)

# Inference Pipeline:
The complete inference process includes:

Classification: Identify waste type (liquid/solid)

Routing: Send to appropriate detection model

Detection: Solid waste object detection

Segmentation: Oil spill segmentation

Results: Save processed images with annotations

Load trained model
model.load_state_dict(torch.load('model_weights.pth'))

Perform inference
results = model.predict(image_path)
# Model Performance
The models achieve:

Classification: High accuracy in waste type identification

Detection: mAP50 > 0.75 for solid waste objects

Segmentation: Precise oil spill boundary detection

Evaluation Metrics: Precision, Recall, F1-Score, Confusion Matrix

# Configuration:
Update the following paths in the code:

Dataset directories

Model save paths

Output directories for processed images

# Output:
The pipeline generates:

Classified images (liquid/solid)

Bounding boxes for solid waste

Segmentation masks for oil spills

Performance metrics and visualizations

Processed images saved in organized directories

# Notes:
Ensure proper GPU configuration for faster training

Adjust batch size based on available GPU memory

Modify image size according to your requirements

Update class names in YAML files to match your dataset

# Support:
For issues related to model training or inference, check:

CUDA compatibility

Dataset format and structure

Memory requirements

Library versions compatibility
