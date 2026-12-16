# Object Detection and Image Segmentation

## Week 3 – Computer Vision Internship

An end-to-end computer vision project focused on **object detection and semantic image segmentation** using the PASCAL VOC 2012 dataset. The project covers dataset exploration, annotation processing, model training, evaluation, visualization, and error analysis.

## Project Objectives

- Explore and analyze the PASCAL VOC 2012 dataset.
- Analyze object classes, bounding boxes, and segmentation masks.
- Create reproducible training, validation, and testing splits.
- Convert PASCAL VOC annotations into YOLO format.
- Train and evaluate an object detection model.
- Implement semantic image segmentation using a pretrained deep learning model.
- Evaluate model performance using standard computer vision metrics.
- Visualize predictions and analyze model errors.
- Organize experimental results and model artifacts.

## Dataset

**PASCAL VOC 2012**

The dataset contains 20 object categories, along with background labels for semantic segmentation.

It includes:
- Images and object annotations (XML).
- Class segmentation masks.
- Object segmentation masks.
- Image sets for training and validation.

The dataset was accessed through Kaggle input storage and is not included in this repository.

### Segmentation Dataset Split

| Dataset | Images |
|---|---:|
| Training | 2,039 |
| Validation | 437 |
| Testing | 437 |
| **Total** | **2,913** |

The segmentation split uses a fixed random seed of 42. The test set was reserved for final evaluation.

## Project Workflow

### 1. Dataset Exploration and Analysis

- Dataset inventory and image inspection.
- Class distribution analysis.
- Bounding-box analysis.
- Image dimension analysis.
- Segmentation mask inspection.
- Pixel-level class distribution analysis.

### 2. Object Detection

**Model:** YOLOv8n (Ultralytics)

Workflow:
- Converted PASCAL VOC XML annotations into YOLO format.
- Validated converted annotations.
- Trained the YOLOv8n model.
- Evaluated the model on the held-out test set.
- Generated prediction visualizations.
- Analyzed class-wise performance.

#### Object Detection Results

| Metric | Score |
|---|---:|
| Precision | 0.747 |
| Recall | 0.607 |
| mAP@50 | 0.697 |
| mAP@50–95 | 0.489 |

**Test dataset:**
- Images: 1,731
- Object instances: 4,732

### 3. Semantic Image Segmentation

**Model:** DeepLabV3 with ResNet50 backbone

The model was initialized using pretrained `COCO_WITH_VOC_LABELS_V1` weights from Torchvision.

Workflow:
- Prepared image and segmentation mask datasets.
- Resized images and masks to 256 × 256.
- Applied image normalization and horizontal flipping augmentation.
- Trained the model for 3 epochs.
- Used CrossEntropyLoss with ignore index 255 for void pixels.
- Selected the best checkpoint using validation loss.
- Evaluated on the held-out test dataset.
- Generated ground-truth versus predicted mask visualizations.

#### Semantic Segmentation Results

| Metric | Score |
|---|---:|
| Pixel Accuracy | 0.9012 |
| Mean IoU (21 classes) | 0.6053 |
| Foreground Mean IoU (20 classes) | 0.5904 |

**Training configuration:**

| Parameter | Value |
|---|---|
| Architecture | DeepLabV3-ResNet50 |
| Input size | 256 × 256 |
| Batch size | 8 |
| Epochs | 3 |
| Learning rate | 0.0001 |
| Optimizer | Adam |
| Loss function | CrossEntropyLoss |
| Ignore index | 255 |

The best validation checkpoint was saved after Epoch 1, with a validation loss of 0.3588.

### 4. Evaluation and Visualization

The project includes:
- Object detection test metrics.
- Detection prediction visualizations.
- Segmentation pixel accuracy and IoU metrics.
- Per-class segmentation IoU.
- Segmentation confusion matrix.
- Training and validation loss history.
- Ground-truth and predicted segmentation mask comparisons.

## Repository Structure

```text
Object-Detection-Segmentation/
│
├── dataset_analysis/       # Dataset exploration and statistics
│
├── splits/                 # Reproducible dataset splits
│
├── converted_data/         # Converted YOLO annotations and configuration
│
├── detection/              # YOLOv8 object detection experiments
│
├── segmentation/
│   ├── analysis/           # Segmentation dataset analysis
│   │   └── sample_masks/   # Sample images and segmentation masks
│   │
│   ├── models/             # Trained segmentation model weights
│   │
│   └── results/            # Evaluation metrics and visualizations
│
├── error_analysis/         # Detection error analysis
│
├── custom_annotation/      # Custom annotation experiments
│
├── foundation_models/      # Foundation model experiments
│
├── reports/                # Intermediate results and reports
│
├── .gitignore
└── README.md
```

## Technologies and Tools

- **Programming Language:** Python
- **Deep Learning:** PyTorch, Torchvision
- **Object Detection:** Ultralytics YOLOv8
- **Data Processing:** NumPy, Pandas
- **Image Processing:** Pillow
- **Visualization:** Matplotlib
- **Environment:** Kaggle Notebooks
- **Hardware:** NVIDIA Tesla T4 GPU
- **Version Control:** Git and GitHub

## Reproducibility

The experiments were conducted using Kaggle notebooks with GPU acceleration.

To reproduce the workflows:

1. Open a Kaggle notebook.
2. Add the PASCAL VOC 2012 dataset as an input dataset.
3. Clone this repository or use its project files.
4. Prepare the dataset and generate the required splits.
5. Execute the object detection or segmentation workflow.
6. Evaluate the models and generate visualizations.

The dataset must be downloaded or attached separately because it is not stored in this repository.

## Results and Artifacts

- [Object Detection Results](reports/intermediate_results/)
- [Segmentation Analysis](segmentation/analysis/)
- [Segmentation Model](segmentation/models/)
- [Segmentation Evaluation Results](segmentation/results/)



---

## Dockerized Computer Vision Application

A Streamlit application combining YOLOv8 object detection and DeepLabV3 semantic segmentation for the PASCAL VOC 2012 dataset.

### Features
- YOLOv8 object detection
- DeepLabV3 semantic segmentation
- Pretrained model weights
- CPU-based inference
- Docker containerization

### Run with Docker

**1. Clone the repository**
```bash
git clone https://github.com/rabiaasif294/Object-Detection-Segmentation.git
```

**2. Navigate to the Docker application**
```bash
cd Object-Detection-Segmentation/docker_app
```

**3. Build the image**
```bash
docker build -t week3-computer-vision .
```

**4. Run the container**
```bash
docker run -d --name week3-cv-app -p 8501:8501 week3-computer-vision
```

**5. Open the application**

Visit http://localhost:8501

The Dockerfile automatically downloads the pretrained model weights from GitHub LFS.

See [`docker_app`](docker_app/) for the application source and Docker configuration.




## Project Status

**Completed milestones:**
- Dataset exploration and analysis.
- Object detection annotation conversion and validation.
- YOLOv8n training and test evaluation.
- Detection prediction visualization.
- Segmentation dataset preparation.
- DeepLabV3-ResNet50 training and test evaluation.
- Segmentation prediction visualization.
- Model and evaluation artifact organization.
- GitHub synchronization.

Additional experiments involving custom annotations and foundation models are maintained as separate project areas.

---

**Repository:** [Object-Detection-Segmentation](https://github.com/rabiaasif294/Object-Detection-Segmentation)

**Dataset:** PASCAL VOC 2012

**Project:** Week 3 – Computer Vision Internship
