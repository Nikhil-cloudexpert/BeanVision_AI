 <div align="center">

# ☕ BeanVisionAI

### AI-Powered Coffee Bean Quality Assessment System

**YOLOv8 Instance Segmentation • DINOv2 Feature Extraction • CoffeeMLP Classification**

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/YOLOv8-Instance%20Segmentation-7B68EE?style=for-the-badge" alt="YOLOv8">
  <img src="https://img.shields.io/badge/DINOv2-Feature%20Extraction-FF6F00?style=for-the-badge" alt="DINOv2">
  <img src="https://img.shields.io/badge/OpenCV-Computer%20Vision-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV">
  <img src="https://img.shields.io/badge/ONNX-Model%20Interoperability-005CED?style=for-the-badge&logo=onnx&logoColor=white" alt="ONNX">
  <img src="https://img.shields.io/badge/Google%20Colab-Experimentation-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab">
  <img src="https://img.shields.io/badge/License-MIT-F5C518?style=for-the-badge" alt="MIT License">
</p>

**An end-to-end computer vision and deep learning research project for identifying, segmenting, extracting and classifying individual coffee beans.**

[![GitHub Repository](https://img.shields.io/badge/GitHub-Nikhil--cloudexpert%2FBeanVision__AI-181717?style=flat&logo=github)](https://github.com/Nikhil-cloudexpert/BeanVision_AI)

[🚀 Features](#-features) ·
[🧠 Architecture](#-ai-architecture) ·
[📂 Dataset](#-dataset) ·
[📊 Results](#-model-performance) ·
[⚙️ Installation](#️-installation) ·
[🛣️ Roadmap](#️-roadmap)

</div>

---

# 📖 Overview

**BeanVisionAI** is a research-oriented computer vision system developed for automated coffee bean quality assessment using deep learning.

Coffee bean quality inspection is traditionally performed through manual visual examination. Although human inspection remains useful, it can be time-consuming, subjective and difficult to standardise when dealing with large quantities of beans.

BeanVisionAI explores a multi-stage approach to this problem by combining instance segmentation, pretrained visual feature extraction and supervised classification.

Instead of treating an entire coffee bean image as a single classification input, the system first identifies individual bean instances, extracts them from their surrounding background, and then analyses each bean independently.

The complete research pipeline combines:

- **YOLOv8n Instance Segmentation** to identify individual coffee beans and generate segmentation masks.
- **Mask-based Bean Extraction** to isolate individual beans from the original image.
- **DINOv2-base** to extract general-purpose visual representations from individual bean images.
- **768-dimensional CLS-token embeddings** to represent the visual characteristics of each bean.
- **CoffeeMLP**, a custom Multi-Layer Perceptron, to classify extracted feature vectors into seven predefined categories.
- **Evaluation and Error Analysis** to examine segmentation and classification performance separately.
- **ONNX Model Export** to investigate model portability and future deployment possibilities.

The project was developed as part of research work in Thailand during a research internship at King Mongkut's Institute of Technology Ladkrabang (KMITL).

The broader objective is to establish a modular AI-based inspection pipeline that can eventually support real-time coffee bean quality assessment and automated sorting.

> **Research principle:** BeanVisionAI separates bean localisation and segmentation from visual classification. This makes it possible to evaluate individual stages, inspect intermediate outputs and identify where errors occur in the complete pipeline.

## 🎯 Project Objectives

The primary objectives of BeanVisionAI are:

- Automatically identify individual coffee beans in input images.
- Generate instance-level segmentation masks for bean extraction.
- Separate individual beans from complex image backgrounds.
- Apply consistent preprocessing before feature extraction.
- Use pretrained visual representations to reduce dependence on training a feature extractor from scratch.
- Generate meaningful 768-dimensional visual embeddings using DINOv2.
- Develop a lightweight supervised classifier for seven coffee bean categories.
- Evaluate segmentation and classification performance independently.
- Analyse classification errors and identify difficult categories.
- Investigate portable model formats and edge-computing possibilities.
- Establish a foundation for future camera-based inspection and automated sorting systems.

---

# ✨ Features

## 🔍 Computer Vision

- Coffee bean detection and localisation
- Instance-level segmentation
- Individual bean mask generation
- Mask-based image extraction
- Bounding-box-based cropping
- Background handling and removal
- Image preprocessing
- Visualisation of segmentation outputs

## 🧠 Deep Learning

- YOLOv8n-seg for instance segmentation
- Pretrained DINOv2-base visual encoder
- Frozen feature extraction
- 768-dimensional CLS-token representations
- Custom CoffeeMLP classifier
- Batch normalisation and dropout
- Seven-class prediction

## 📊 Model Evaluation

- Segmentation precision and recall
- Mean Average Precision (mAP)
- Classification accuracy
- Per-class precision, recall and F1-score
- Macro and weighted averages
- Confusion matrix visualisation
- Normalised confusion matrix
- Per-sample prediction analysis
- CSV and JSON evaluation outputs

## ⚙️ Research and Engineering

- Modular pipeline architecture
- Separate model training and inference stages
- Precomputed feature storage
- Train, validation and test partitions
- Google Colab-based experimentation
- Google Drive-based dataset and checkpoint storage
- ONNX export investigation
- Git and GitHub version control

---

# 🧠 AI Architecture

BeanVisionAI follows a sequential **segmentation → extraction → feature extraction → classification** architecture.

Each stage performs a distinct task and passes its output to the next component.

## Complete pipeline

```mermaid
flowchart TD
    A["☕ Raw Coffee Bean Image"] --> B["Image Loading and Preprocessing"]

    B --> C["YOLOv8n Instance Segmentation"]

    C --> D["Bounding Boxes + Instance Masks"]

    D --> E["Mask Validation and Processing"]

    E --> F["Individual Bean Extraction"]

    F --> G["Background Handling and Cropping"]

    G --> H["DINOv2 Image Processor"]

    H --> I["DINOv2-base Feature Extractor"]

    I --> J["768-D CLS Token Embeddings"]

    J --> K["CoffeeMLP Classifier"]

    K --> L["Seven-Class Prediction"]

    L --> M["Quality Assessment and Evaluation"]

    M --> N["Prediction Reports and Visualisations"]

    classDef input fill:#f7e7c6,stroke:#9a6b22,color:#2b2112;
    classDef vision fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef feature fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;

    class A input;
    class B,C,D,E,F,G vision;
    class H,I,J,K feature;
    class L,M,N output;
```

## Pipeline stages

| Stage | Component | Input | Output |
|---|---|---|---|
| 1 | Image loading | Source image | RGB image |
| 2 | YOLOv8n-seg | RGB image | Boxes, masks and confidence scores |
| 3 | Bean extraction | Image and masks | Individual bean images |
| 4 | Image preprocessing | Bean images | Normalised image tensors |
| 5 | DINOv2-base | Image tensors | 768-dimensional embeddings |
| 6 | CoffeeMLP | Feature embeddings | Seven class scores |
| 7 | Prediction mapping | Class scores | Predicted class labels |
| 8 | Evaluation | Predictions and ground truth | Metrics and visualisations |

The separation of these stages allows the segmentation model, feature extractor and classifier to be developed and evaluated independently.

---

# 🔬 Core AI Components

## 1. YOLOv8n Instance Segmentation

<details>
<summary><strong>About the segmentation stage</strong></summary>

YOLOv8n-seg is responsible for locating individual coffee beans and generating pixel-level segmentation masks.

Unlike ordinary object detection, which primarily predicts bounding boxes, instance segmentation provides a mask for each detected object.

This distinction is important for coffee bean inspection because the classifier should receive an isolated bean image rather than an entire image containing multiple beans and background regions.

</details>

### Responsibilities

- Identify individual bean instances.
- Predict bounding boxes.
- Generate instance segmentation masks.
- Estimate detection confidence.
- Provide spatial information for downstream extraction.

### Model output

```text
YOLOv8n-seg
     |
     v
Detected Bean Instance
     |
     |--- Bounding Box
     |
     |--- Segmentation Mask
     |
     |--- Confidence Score
     |
     v
Bean Extraction
```

### Recorded training configuration

| Parameter | Recorded value |
|---|---|
| Model | YOLOv8n-seg |
| Initial checkpoint | `yolov8n-seg.pt` |
| Training framework | Ultralytics |
| Recorded epochs | 150 |
| Batch size | 16 |
| Image size | 1024 × 1024 |
| Recorded learning rate | 0.01 |
| Reported checkpoint | `v8_75.pt` |

The experiment configuration and final checkpoint should be verified together when reproducing the reported segmentation results.

### Previously reported segmentation metrics

| Metric | Result |
|---|---:|
| Precision | **97.59%** |
| Recall | **89.27%** |
| mAP@50 | **94.87%** |
| mAP@50–95 | **92.62%** |

These are previously reported segmentation experiment results, not classification metrics or Raspberry Pi deployment measurements.

---

## 2. Individual Bean Extraction

After YOLOv8 generates segmentation masks, the next stage extracts individual bean regions.

The purpose of this stage is to reduce irrelevant background information and provide a more consistent input to the feature extractor.

### Extraction workflow

```text
Original Image
      |
      v
YOLOv8 Segmentation
      |
      v
Instance Mask
      |
      v
Mask Application
      |
      v
Bounding Region Crop
      |
      v
Background Handling
      |
      v
Individual Bean Image
```

### Processing considerations

- Apply the predicted mask to the original image.
- Use the bounding region to crop the bean.
- Preserve the bean's relevant visual characteristics.
- Handle pixels outside the segmentation mask consistently.
- Avoid removing defect information near bean boundaries.
- Ensure extracted images retain sufficient visual detail.

The extracted bean images become the inputs to DINOv2.

---

## 3. DINOv2 Feature Extraction

<details>
<summary><strong>Why DINOv2?</strong></summary>

DINOv2 is a family of vision transformer models trained using self-supervised learning.

Its pretrained visual representations can capture useful image characteristics without requiring the feature extractor to be trained from scratch on the project's relatively limited labelled dataset.

BeanVisionAI uses DINOv2 as a frozen feature extractor. The encoder generates visual representations, while the downstream CoffeeMLP learns the task-specific classification boundaries.

</details>

### Model

| Property | Configuration |
|---|---|
| Model | `facebook/dinov2-base` |
| Framework | Hugging Face Transformers |
| Model architecture | Vision Transformer |
| Feature dimension | 768 |
| Embedding type | CLS-token embedding |
| Training approach | Frozen feature extraction |
| Fine-tuning | Not performed in the recorded workflow |

### Feature extraction workflow

```text
Individual Bean Image
        |
        v
Hugging Face Image Processor
        |
        v
Image Resizing and Normalisation
        |
        v
DINOv2-base
        |
        v
Last Hidden State
        |
        v
CLS Token Selection
        |
        v
768-Dimensional Embedding
        |
        v
Saved Feature Dataset
```

The embedding is obtained from the CLS token representation:

```python
outputs.last_hidden_state[:, 0, :]
```

Each extracted bean is represented by a 768-dimensional feature vector.

### Why precompute embeddings?

Instead of repeatedly running DINOv2 during every classifier experiment, the feature extraction stage stores the generated embeddings.

This provides several advantages:

- Reduces repeated feature extraction computation.
- Makes classifier experimentation faster.
- Separates representation learning from classification.
- Allows different classifiers to be evaluated on the same features.
- Simplifies storage of feature vectors and their corresponding labels.

### Feature dataset

```text
DINO_Features/
│
├── train_data.npz
├── valid_data.npz
├── test_data.npz
│
└── mlp_classifier.pth
```

Recorded feature dimensions:

| Split | Feature shape | Label shape |
|---|---|---|
| Training | `(4368, 768)` | `(4368,)` |
| Validation | `(182, 768)` | `(182,)` |
| Testing | `(215, 768)` | `(215,)` |

Each row in a feature matrix corresponds to one extracted bean, and its label must remain aligned with that row.

---

## 4. CoffeeMLP Classification

The final classification stage uses a custom Multi-Layer Perceptron called **CoffeeMLP**.

It receives the 768-dimensional DINOv2 embedding and predicts one of the seven predefined coffee bean categories.

### Architecture

```text
DINOv2 Feature Vector
       |
       v
    768 Input
       |
       v
 Linear Layer
  768 → 512
       |
       v
Batch Normalisation
       |
       v
     ReLU
       |
       v
   Dropout 0.30
       |
       v
 Linear Layer
  512 → 256
       |
       v
Batch Normalisation
       |
       v
     ReLU
       |
       v
   Dropout 0.20
       |
       v
 Linear Layer
   256 → 7
       |
       v
 Seven Class Scores
       |
       v
 Predicted Category
```

### Architecture summary

| Block | Input | Output | Components |
|---|---:|---:|---|
| Input | — | 768 | DINOv2 embedding |
| Hidden layer 1 | 768 | 512 | Linear, BatchNorm, ReLU, Dropout |
| Hidden layer 2 | 512 | 256 | Linear, BatchNorm, ReLU, Dropout |
| Output layer | 256 | 7 | Linear classification layer |

### Regularisation

The hidden layers use:

- Batch Normalisation
- ReLU activation
- Dropout with probability 0.30 in the first hidden block
- Dropout with probability 0.20 in the second hidden block

The final layer produces seven class scores. The predicted class is obtained using the highest-scoring output.

### Recorded training configuration

| Parameter | Recorded value |
|---|---|
| Architecture | `768 → 512 → 256 → 7` |
| Loss function | Cross Entropy |
| Optimiser | Adam |
| Learning rate | 0.001 |
| Number of epochs | 30 |
| First dropout | 0.30 |
| Second dropout | 0.20 |
| Checkpoint selection | Best validation accuracy |
| Saved checkpoint | `mlp_classifier.pth` |

The exact training batch size and random seed should be retrieved from the original training notebook before attempting an exact reproduction.

---

# 🏷️ Supported Classification Classes

BeanVisionAI currently uses seven classification categories.

| Class ID | Class name | Description |
|---:|---|---|
| `0` | `cut` | Cut or damaged bean |
| `1` | `good` | Good-quality bean |
| `2` | `husk` | Husk material |
| `3` | `immature` | Immature bean |
| `4` | `parchment` | Parchment-covered bean |
| `5` | `partial-black` | Partially black bean |
| `6` | `shell` | Shell-like material |

### Class mapping

```python
CLASS_NAMES = {
    0: "cut",
    1: "good",
    2: "husk",
    3: "immature",
    4: "parchment",
    5: "partial-black",
    6: "shell",
}
```

The class indices must remain consistent across:

- Dataset annotations
- Dataset configuration
- Feature labels
- MLP training
- Model evaluation
- Inference and prediction mapping

---

# 📂 Dataset

## Dataset background

The coffee bean dataset was prepared by the research team during research work in Thailand.

An important part of the project involved working with coffee bean images and their corresponding annotations rather than relying entirely on generic image classification datasets.

The dataset was organised for YOLO-format instance segmentation and subsequently used to create individual bean images and DINOv2 feature representations.

### Dataset organisation

```text
CoffeeBeanMasking/
│
├── train/
│   ├── images/
│   └── labels/
│
├── valid/
│   ├── images/
│   └── labels/
│
├── test/
│   ├── images/
│   └── labels/
│
└── data.yaml
```

The `data.yaml` file defines the dataset paths and class information used by the segmentation training workflow.

## Dataset split statistics

The recorded segmentation dataset contains:

| Split | Number of images |
|---|---:|
| Training | 2,070 |
| Validation | 86 |
| Testing | 86 |
| **Total** | **2,242** |

The corresponding extracted bean-instance counts used in the feature dataset are:

| Split | Bean instances | Feature dimension |
|---|---:|---:|
| Training | 4,368 | 768 |
| Validation | 182 | 768 |
| Testing | 215 | 768 |
| **Total** | **4,765** | **768** |

The image counts and bean-instance counts describe different units: one image can contain multiple bean instances.

## Class distribution

The recorded feature dataset has the following class distribution:

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| `cut` | 822 | 5 | 23 | 850 |
| `good` | 980 | 55 | 58 | 1,093 |
| `husk` | 348 | 11 | 54 | 413 |
| `immature` | 561 | 11 | 11 | 583 |
| `parchment` | 597 | 58 | 11 | 666 |
| `partial-black` | 439 | 15 | 31 | 485 |
| `shell` | 621 | 21 | 27 | 669 |
| **Total** | **4,368** | **176** | **215** | **4,759** |

<sub>Note: The split totals in this class-level table should be reconciled with the recorded feature-array shapes before publication. The feature arrays report 182 validation instances and 4,765 total instances. Do not silently treat these two records as identical.</sub>

## Dataset considerations

Several factors can influence the quality of the resulting models:

- Class imbalance between coffee bean categories.
- Variations in lighting and image backgrounds.
- Differences in bean orientation and surface appearance.
- Annotation consistency and segmentation boundary quality.
- Overlapping or touching bean instances.
- Small or partially visible beans.
- Consistency between image preprocessing during training and inference.

The test partition should remain independent from model selection and hyperparameter tuning.

> **Dataset availability:** Before redistributing raw images or annotations, confirm that the research team, collaborators and institution permit public redistribution and include any required attribution.

---

# 🔄 Data Processing Pipeline

The dataset preparation and model workflow can be summarised as follows:

```mermaid
flowchart TD
    A["Raw Coffee Bean Images"] --> B["Dataset Organisation"]
    B --> C["Annotation and Label Validation"]
    C --> D["Train / Validation / Test Splits"]
    D --> E["YOLOv8 Segmentation Training"]
    E --> F["Segmentation Predictions"]
    F --> G["Bean Mask Extraction"]
    G --> H["Individual Bean Images"]
    H --> I["DINOv2 Preprocessing"]
    I --> J["768-D Feature Extraction"]
    J --> K["Feature and Label Storage"]
    K --> L["CoffeeMLP Training"]
    L --> M["Validation and Model Selection"]
    M --> N["Final Test Evaluation"]
```

The pipeline maintains separate data representations for segmentation and classification:

| Stage | Data representation |
|---|---|
| Segmentation | Original images and YOLO-format labels |
| Extraction | Individual cropped bean images |
| Feature extraction | 768-dimensional embeddings |
| Classification | Embeddings and integer class labels |
| Evaluation | Predicted classes and ground-truth labels |

---

# 📊 Model Performance

BeanVisionAI evaluates segmentation and classification as separate tasks.

This distinction is important because strong classification performance on precomputed features does not automatically establish the performance of the complete image-to-prediction pipeline.

## 1. YOLOv8n Segmentation Results

The previously recorded YOLOv8 segmentation experiment reported:

| Metric | Result |
|---|---:|
| Precision | **97.59%** |
| Recall | **89.27%** |
| mAP@50 | **94.87%** |
| mAP@50–95 | **92.62%** |

These metrics describe the segmentation experiment and should be associated with the relevant checkpoint and dataset evaluation configuration when reproduced.

## 2. DINOv2 + CoffeeMLP Classification Results

The CoffeeMLP classifier was evaluated using the precomputed DINOv2 test feature matrix.

The test set contains 215 samples, each represented by a 768-dimensional feature vector.

<div align="center">

### Test-set performance

| Metric | Result |
|:---|---:|
| **Accuracy** | **89.77%** |
| Macro Precision | 89% |
| Macro Recall | 90% |
| Macro F1-score | 89% |
| Weighted F1-score | 90% |
| Test samples | 215 |

</div>

### Per-class classification report

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| `cut` | 0.85 | 0.96 | 0.90 | 23 |
| `good` | 0.94 | 1.00 | 0.97 | 58 |
| `husk` | 0.98 | 0.80 | 0.88 | 54 |
| `immature` | 0.90 | 0.82 | 0.86 | 11 |
| `parchment` | 0.92 | 1.00 | 0.96 | 11 |
| `partial-black` | 0.83 | 0.81 | 0.82 | 31 |
| `shell` | 0.81 | 0.93 | 0.86 | 27 |
| **Macro average** | **0.89** | **0.90** | **0.89** | **215** |
| **Weighted average** | **0.90** | **0.90** | **0.90** | **215** |

*Values are rounded to two decimal places.*

## 3. Results interpretation

The classification results show that CoffeeMLP can distinguish the seven predefined categories using the visual representations extracted by DINOv2.

Some observations from the test-set report:

- **Good:** achieved an F1-score of 0.97, with perfect recall on the recorded test samples.
- **Parchment:** achieved an F1-score of 0.96, although the test support is relatively small.
- **Cut:** achieved an F1-score of 0.90.
- **Husk:** achieved high precision but comparatively lower recall.
- **Immature:** has limited test support, so its result should be interpreted cautiously.
- **Partial-black:** represents an area for further error analysis.
- **Shell:** has comparatively lower precision, suggesting that some predictions may be confused with other categories.

These observations motivate further investigation into class-specific errors, dataset balance and the quality of extracted bean images.

> **Important:** The 89.77% accuracy is the MLP classification result on precomputed DINOv2 test features. It is not the end-to-end accuracy of YOLOv8 segmentation, bean extraction, DINOv2 and CoffeeMLP combined.

## 4. Evaluation visualisations

The evaluation workflow produces raw and normalised confusion matrices to help analyse model predictions.

### Raw confusion matrix

![CoffeeMLP raw confusion matrix](outputs/confusion_matrix/confusion_matrix.png)

### Normalised confusion matrix

![CoffeeMLP normalised confusion matrix](outputs/confusion_matrix/confusion_matrix_normalized.png)

The confusion matrices help identify:

- Correct predictions for each class.
- Categories that are frequently confused.
- Class-specific weaknesses.
- Potential effects of class imbalance.

The normalisation convention should be interpreted using the evaluation script and the figure labels.

## 5. Evaluation artifacts

The MLP evaluation script generates the following outputs:

| Artifact | Location |
|---|---|
| Raw confusion matrix | `outputs/confusion_matrix/confusion_matrix.png` |
| Normalised confusion matrix | `outputs/confusion_matrix/confusion_matrix_normalized.png` |
| Confusion matrix data | `outputs/confusion_matrix/confusion_matrix.csv` |
| Classification report | `outputs/metrics/classification_report.csv` |
| Evaluation summary | `outputs/metrics/evaluation_summary.json` |
| Per-sample predictions | `outputs/predictions.csv` |
| Evaluation log | `outputs/logs/mlp_evaluation.txt` |

These outputs make it possible to inspect performance beyond a single overall accuracy value.

---

# 🛠️ Technology Stack

| Category | Technology | Role |
|---|---|---|
| Programming | **Python** | Core implementation |
| Deep Learning | **PyTorch** | Neural network development and inference |
| Segmentation | **YOLOv8** | Bean instance segmentation |
| Feature Extraction | **DINOv2** | Visual feature representation |
| Classification | **CoffeeMLP** | Seven-class classification |
| Computer Vision | **OpenCV** | Image processing |
| Numerical Computing | **NumPy** | Feature and label arrays |
| Data Analysis | **Pandas** | Dataset and experiment analysis |
| Visualisation | **Matplotlib** | Graphs and evaluation plots |
| Evaluation | **scikit-learn** | Classification metrics |
| Annotation | **Roboflow** | Dataset annotation and preparation |
| Experimentation | **Jupyter Notebook** | Research workflow |
| GPU Environment | **Google Colab** | Training and experimentation |
| Storage | **Google Drive** | Dataset, checkpoints and feature storage |
| Model Interchange | **ONNX** | Portable model representation |
| Version Control | **Git** | Source control |
| Repository Hosting | **GitHub** | Collaboration and project management |

---

# 🗂️ Repository Structure

The main repository is organised around data, models, notebooks, source code, documentation and evaluation outputs.

```text
BeanVision_AI/
│
├── configs/
│   └── Configuration files
│
├── data/
│   ├── annotations/
│   │
│   ├── processed/
│   │   ├── train_data.npz
│   │   ├── valid_data.npz
│   │   └── test_data.npz
│   │
│   └── raw/
│       └── CoffeeBeanMasking/
│           ├── train/
│           │   ├── images/
│           │   └── labels/
│           │
│           ├── valid/
│           │   ├── images/
│           │   └── labels/
│           │
│           ├── test/
│           │   ├── images/
│           │   └── labels/
│           │
│           └── data.yaml
│
├── docs/
│   └── Project documentation
│
├── models/
│   ├── checkpoints/
│   ├── DINOV2/
│   ├── MLP/
│   │   └── mlp_classifier.pth
│   │
│   ├── ONNX/
│   │
│   └── yolov8/
│       ├── best.pt
│       └── v8_75.pt
│
├── notebooks/
│   └── Research and experimentation notebooks
│
├── outputs/
│   ├── confusion_matrix/
│   ├── logs/
│   ├── metrics/
│   └── predictions.csv
│
├── src/
│   ├── app.py
│   ├── evaluate_mlp.py
│   ├── pipeline.py
│   └── quality.py
│
├── tests/
│   └── Test files
│
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

*Note: This is a documentation-oriented representation of the project structure. Confirm optional folders, checkpoints and generated artifacts against the current repository checkout before treating every listed path as present.*

---

# ⚙️ Installation

## 1. Clone the repository

```bash
git clone https://github.com/Nikhil-cloudexpert/BeanVision_AI.git
cd BeanVision_AI
```

## 2. Create a virtual environment

### Windows

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

## 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Use a PyTorch build compatible with the installed Python version and available hardware.

For model training and feature extraction, a CUDA-capable GPU is recommended.

## 4. Recommended environment

The research workflow can be performed using:

- Local Python environments
- Jupyter Notebook
- Google Colab
- Google Drive
- CUDA-enabled GPU environments

Google Colab was used for the recorded experimentation workflow, with Google Drive serving as storage for datasets, checkpoints and extracted feature arrays.

---

# 🏋️ Training Workflow

The model development process is separated into four primary stages.

## Stage 1 — YOLOv8n Segmentation Training

Train the segmentation model using the annotated coffee bean dataset.

Example Ultralytics command:

```bash
yolo task=segment mode=train \
  model=yolov8n-seg.pt \
  data=path/to/data.yaml \
  epochs=150 \
  imgsz=1024 \
  batch=16
```

The exact training parameters should match the experiment being reproduced.

The trained model generates segmentation masks and bounding boxes for individual bean instances.

## Stage 2 — Individual Bean Extraction

Use the segmentation predictions to isolate each bean.

```text
Input Image
     |
     v
YOLOv8n-seg
     |
     v
Instance Masks
     |
     v
Mask Application
     |
     v
Bounding Region Crop
     |
     v
Individual Bean Images
```

Inspect extracted samples to ensure that the masks preserve relevant bean boundaries and defect information.

## Stage 3 — DINOv2 Feature Extraction

Process the extracted bean images using the pretrained `facebook/dinov2-base` model.

```text
Individual Bean Image
        |
        v
DINOv2 Image Processor
        |
        v
Frozen DINOv2 Encoder
        |
        v
CLS Token Representation
        |
        v
768-D Feature Vector
        |
        v
Save Features and Labels
```

The embeddings and their corresponding labels are saved separately for training, validation and testing.

## Stage 4 — CoffeeMLP Training

Train CoffeeMLP using the precomputed feature arrays.

```text
Training Embeddings
       |
       v
CoffeeMLP
       |
       v
Seven Class Scores
       |
       v
Validation
       |
       v
Best Checkpoint Selection
       |
       v
mlp_classifier.pth
```

The validation partition is used for model selection. The test partition should remain reserved for final evaluation.

---

# 🔍 Evaluation

The main repository includes a dedicated MLP evaluation script:

```text
src/evaluate_mlp.py
```

The script evaluates the saved classifier using precomputed test features.

### Expected inputs

```text
data/processed/test_data.npz
models/MLP/mlp_classifier.pth
```

### Run evaluation

From the repository root:

```bash
python src/evaluate_mlp.py
```

### Evaluation workflow

```mermaid
flowchart TD
    A["Load Test Feature Array"] --> B["Load Ground Truth Labels"]
    B --> C["Load CoffeeMLP Checkpoint"]
    C --> D["Generate Predictions"]
    D --> E["Calculate Classification Metrics"]
    E --> F["Generate Confusion Matrices"]
    F --> G["Save Reports and Predictions"]

    classDef data fill:#dbeafe,stroke:#2563eb,color:#172554;
    classDef model fill:#ede9fe,stroke:#7c3aed,color:#2e1065;
    classDef output fill:#dcfce7,stroke:#16a34a,color:#052e16;

    class A,B data;
    class C,D model;
    class E,F,G output;
```

> **Evaluation scope:** `evaluate_mlp.py` evaluates the classifier using saved DINOv2 features. It does not independently rerun YOLOv8 segmentation or DINOv2 feature extraction.

---

# 📦 ONNX Export and Deployment Investigation

BeanVisionAI also explored exporting trained models to ONNX to investigate model portability beyond the original PyTorch environment.

ONNX provides an interoperable representation that can be used by compatible inference runtimes.

### Deployment investigation workflow

```text
Trained PyTorch Model
        |
        v
    ONNX Export
        |
        v
ONNX Model File
        |
        v
Runtime Compatibility
        |
        v
Target Hardware Testing
        |
        v
Performance Evaluation
```

### Earlier Arduino UNO Q exploration

The project also explored the **Arduino UNO Q** as an edge-computing platform during an earlier phase of development.

The hardware investigation involved the Qualcomm Dragonwing QRB2210 platform and considered the possibility of running AI inference outside the original notebook environment.

The deployment investigation should be understood as a separate engineering activity from model development and evaluation.

Exporting a model to ONNX does not by itself demonstrate that the complete pipeline can run on a target device.

The following stages require separate verification:

| Deployment stage | Status in the earlier investigation |
|---|---|
| Model export to ONNX | Explored / recorded |
| ONNX runtime compatibility | Requires verification |
| Target-device inference | Not established by the earlier investigation |
| Complete multi-model pipeline | Requires further validation |
| On-device latency and memory benchmarking | Requires measurement |

The current Raspberry Pi 5 deployment work is maintained separately from this main research branch.

---

# ⚠️ Limitations

BeanVisionAI is a research prototype, and several limitations should be considered when interpreting its results.

### Dataset limitations

- The dataset has a relatively small number of source images.
- The class distribution is not uniform.
- Some classes have limited test support.
- Variations in lighting, background and bean orientation can influence predictions.
- Annotation quality affects both segmentation and classification.

### Segmentation limitations

- Incorrect masks can remove important bean regions.
- Overlapping beans can complicate instance separation.
- Small or partially visible objects can be difficult to segment.
- Segmentation quality directly affects the quality of downstream extracted images.

### Classification limitations

- CoffeeMLP depends on the quality of DINOv2 embeddings.
- Classification performance depends on consistent image preprocessing.
- The classifier has only been evaluated on the recorded seven-class dataset.
- Performance on unfamiliar bean categories or out-of-distribution images has not been established.

### Deployment limitations

- ONNX export does not guarantee full-pipeline compatibility.
- Edge inference requires separate runtime and hardware validation.
- Real-time throughput and memory requirements must be measured.
- Automated physical sorting requires additional hardware integration and testing.

---

# 🛣️ Roadmap

The project roadmap focuses on improving model reliability, reproducibility and practical deployment.

### Research pipeline

- [x] Establish seven-class coffee bean classification labels
- [x] Prepare the YOLO segmentation dataset
- [x] Develop YOLOv8n instance segmentation workflow
- [x] Implement individual bean extraction
- [x] Integrate DINOv2-base feature extraction
- [x] Generate 768-dimensional feature representations
- [x] Develop CoffeeMLP classifier
- [x] Train the seven-class classifier
- [x] Perform MLP test-set evaluation
- [x] Generate confusion matrices and evaluation reports
- [x] Explore ONNX model export

### Model improvement

- [ ] Expand the dataset with additional bean samples
- [ ] Investigate class imbalance
- [ ] Improve annotation consistency
- [ ] Analyse class-specific confusion patterns
- [ ] Evaluate alternative feature extractors
- [ ] Compare MLP with other classification algorithms
- [ ] Investigate confidence calibration
- [ ] Evaluate robustness to lighting and background variations

### Deployment and integration

- [x] Investigate edge-computing hardware
- [x] Explore Arduino UNO Q as an earlier hardware platform
- [ ] Complete reproducible ONNX runtime validation
- [ ] Benchmark the complete pipeline on target hardware
- [ ] Investigate quantisation and inference optimisation
- [ ] Develop continuous camera-based inspection
- [ ] Explore batch-level quality analytics
- [ ] Investigate automated sorting mechanisms

---

# 🔭 Future Scope

BeanVisionAI provides a foundation for several possible research and engineering extensions.

### 1. Improved Visual Recognition

Explore alternative pretrained vision encoders, feature representations and classification architectures to improve the recognition of visually similar bean categories.

### 2. Dataset Expansion

Collect additional samples under different lighting conditions, backgrounds and bean orientations to improve generalisation.

### 3. Robustness and Reliability

Investigate confidence estimation, out-of-distribution detection and rejection mechanisms for unfamiliar inputs.

### 4. Edge AI Optimisation

Evaluate model quantisation, reduced memory consumption and alternative inference runtimes to make the complete pipeline more practical on resource-constrained hardware.

### 5. Real-Time Inspection

Integrate camera input and continuous image processing to investigate real-time bean quality assessment.

### 6. Automated Sorting

Explore integration with conveyors, actuators and sorting mechanisms after the complete recognition pipeline has been validated.

---

# 🔁 Reproducibility

Reproducibility is important when comparing model performance and validating research findings.

For each experiment, record:

| Area | Information to preserve |
|---|---|
| Dataset | Dataset version and source |
| Annotation | Class mapping and label format |
| Segmentation | YOLOv8 checkpoint and configuration |
| Extraction | Mask processing and cropping procedure |
| Feature extraction | DINOv2 model and image processor |
| Features | Embedding dimensions and split information |
| Classification | CoffeeMLP architecture and checkpoint |
| Training | Optimiser, learning rate, epochs and batch size |
| Evaluation | Test split, metrics and confusion matrix |
| Environment | Python, PyTorch and library versions |
| Hardware | CPU, GPU and available memory |

The test partition should not be used for hyperparameter tuning or checkpoint selection.

The same preprocessing pipeline should be used during feature extraction, evaluation and eventual inference.

---

# 🤝 Contributing

Contributions, suggestions and improvements are welcome.

To contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement and test your changes.
4. Commit your changes with a descriptive message.
5. Open a pull request.

```bash
git checkout -b feature/your-feature

git add .

git commit -m "Describe your changes"

git push origin feature/your-feature
```

For research-related contributions, include the methodology, dataset split, evaluation procedure and relevant results.

Please avoid committing private data, credentials or large generated artifacts unless they are intentionally part of the repository.

---

# 🐛 Issues and Feedback

If you encounter a problem or identify an improvement, open a GitHub issue.

Where possible, include:

- Operating system and Python version
- PyTorch and Ultralytics versions
- Hardware configuration
- Dataset split and configuration
- Model checkpoint
- Relevant error logs
- Steps to reproduce
- Screenshots or evaluation outputs

Repository: [BeanVision_AI](https://github.com/Nikhil-cloudexpert/BeanVision_AI)

---

# 📜 License

This project is distributed under the **MIT License**.

See the [`LICENSE`](LICENSE) file for the complete license terms.

The licences and usage conditions of third-party libraries, pretrained models and datasets remain applicable.

---

# 🙏 Acknowledgements

BeanVisionAI builds on the work of the open-source computer vision and deep learning community.

Special acknowledgement to:

- **YOLOv8 / Ultralytics** — Instance segmentation and object detection.
- **DINOv2 / Meta AI** — Self-supervised visual representations.
- **PyTorch** — Deep learning framework.
- **Hugging Face** — Pretrained model access and image processing.
- **OpenCV** — Computer vision and image processing.
- **NumPy** — Numerical computing.
- **scikit-learn** — Model evaluation and classification metrics.
- **Roboflow** — Dataset annotation and preparation.
- **ONNX** — Model interoperability.
- **Google Colab** — Research experimentation and GPU computing.
- **KMITL SAIG Lab** — Research environment during the Thailand internship.
- **Research collaborators** — Assistance with the coffee bean dataset and research activities.

---

# 📚 References

The project draws on the following foundational tools and research resources:

1. Ultralytics — YOLOv8 documentation: https://docs.ultralytics.com/
2. Oquab et al. — DINOv2: Learning Robust Visual Features without Supervision.
3. PyTorch documentation: https://pytorch.org/docs/
4. Hugging Face Transformers: https://huggingface.co/docs/transformers/
5. ONNX documentation: https://onnx.ai/
6. OpenCV documentation: https://docs.opencv.org/
7. scikit-learn documentation: https://scikit-learn.org/stable/

---

# 📖 Citation

If you use or reference BeanVisionAI in academic work, presentations or derivative projects, please cite the repository and specify the version or commit used.

```bibtex
@software{beanvisionai,
  title  = {BeanVisionAI: AI-Powered Coffee Bean Quality Assessment System},
  author = {Nikhil},
  year   = {2026},
  url    = {https://github.com/Nikhil-cloudexpert/BeanVision_AI}
}
```

---

# 👨‍💻 Author

<div align="center">

## Nikhil

**Computer Science and Engineering — Artificial Intelligence & Machine Learning**

GLA University, Mathura, India

[GitHub](https://github.com/Nikhil-cloudexpert)

</div>

---

<div align="center">

## ☕ BeanVisionAI

### YOLOv8 × DINOv2 × CoffeeMLP

**From individual bean segmentation to intelligent quality assessment.**

*Building a foundation for AI-powered coffee inspection.*

</div>
