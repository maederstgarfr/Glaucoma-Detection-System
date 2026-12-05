# Glaucoma Detection System
### AI-Powered Glaucoma Screening Using Retinal Fundus Images

<p align="center">
  <strong>An Intelligent Deep Learning System for Binary Glaucoma Classification</strong>
</p>

<p align="center">
  <img src="docs\images\project-banner.png" alt="Glaucoma Detection System Banner" width="850">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react" alt="React">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Computer%20Vision-Medical%20AI-purple" alt="Medical AI">
</p>

---

## Overview

The **Glaucoma Detection System** is an AI-powered application designed to classify retinal fundus images into two categories: **Healthy** and **Glaucomatous**.

The project combines deep learning, computer vision, and explainable artificial intelligence to support automated glaucoma screening.

The system uses an EfficientNet-B0 five-fold ensemble model to analyze retinal fundus images and generate predictions. It also integrates Grad-CAM visualization to highlight image regions that contribute to the model's predictions.

The application provides an interactive web interface connected to a FastAPI backend, allowing users to upload retinal images and view classification results and visual explanations.

> **Important:** This system is developed for research and educational purposes. It is not intended to replace professional ophthalmological examination or clinical diagnosis.

## Key Features

- **Binary Classification:** Classifies retinal fundus images as Healthy or Glaucoma.
- **Deep Learning:** Uses an EfficientNet-B0 architecture.
- **Five-Fold Ensemble:** Combines predictions from five independently trained model folds.
- **Explainable AI:** Generates Grad-CAM visualizations to provide insight into model attention.
- **Interactive Web Interface:** Allows users to upload images and view prediction results.
- **REST API:** Uses FastAPI to connect the frontend with the deep learning models.
- **Performance Evaluation:** Supports classification metrics such as accuracy, precision, sensitivity, specificity, F1-score, and ROC-AUC.

## Application Screenshots

The following sections are reserved for screenshots of the developed application.

### 1. Main Dashboard

<!-- Add your dashboard screenshot here -->

<p align="center">
  <img src="docs\images\dashboard.png" alt="Application Dashboard" width="850">
</p>

### 2. Image Analysis and Prediction

<!-- Add your prediction page screenshot here -->

<p align="center">
  <img src="docs\images\prediction.png" alt="Glaucoma Prediction Interface" width="850">
</p>

### 3. Grad-CAM Explainability

<!-- Add your Grad-CAM screenshot here -->

<p align="center">
  <img src="docs\images\gradcam.png" alt="Grad-CAM Visualization" width="850">
</p>

### 4. Model Comparison

<!-- Add your model comparison screenshot here -->

<p align="center">
  <img src="docs\images\model-comparison.png" alt="Model Comparison Dashboard" width="850">
</p>

## System Architecture

The application consists of three main components:

### 1. Frontend

Developed using React and Vite.

Responsibilities:
- Image upload and user interaction
- Displaying classification results
- Presenting prediction probabilities
- Visualizing Grad-CAM heatmaps
- Displaying system information and model results

### 2. Backend

Developed using Python and FastAPI.

Responsibilities:
- Receiving uploaded fundus images
- Image preprocessing
- Loading trained deep learning models
- Performing five-fold ensemble inference
- Generating Grad-CAM visualizations
- Returning prediction results through REST API endpoints

### 3. Deep Learning Models

The primary integrated classification architecture is EfficientNet-B0.

The five-fold ensemble uses independently trained model checkpoints and combines their prediction probabilities to produce the final classification.

**Architecture workflow:**

```text
Retinal Fundus Image
        |
        v
Image Preprocessing
        |
        v
EfficientNet-B0 Models
   (Five-Fold Ensemble)
        |
        v
Probability Aggregation
        |
        v
Binary Classification
   /             \
Healthy        Glaucoma
        |
        v
Grad-CAM Visualization
        |
        v
Results Displayed in Web Interface
```

## Dataset Information

The project uses publicly available retinal fundus image datasets.

| Dataset | Purpose |
|---|---|
| ACRIMA | Model training and validation |
| PAPILA | Model training and validation |
| G1020 | Independent evaluation |
| ORIGA | Not included in the current training pipeline |

### Training Data Preparation

ACRIMA and PAPILA are used to construct the binary classification dataset.

The dataset preparation process includes:

- Mapping images to their corresponding diagnostic labels.
- Converting the diagnostic categories into binary labels.
- Excluding uncertain or suspect cases from binary training.
- Grouping both eyes of the same PAPILA patient during data splitting.
- Applying five-fold cross-validation.

**Binary labels:**

| Label | Class |
|---|---|
| 0 | Healthy |
| 1 | Glaucoma |

The prepared training dataset contains 1,125 definite-label images:

- Healthy: 642 images
- Glaucoma: 483 images

G1020 is reserved for independent evaluation and is not included in the training folds.

## Image Preprocessing

Fundus images are processed before being passed to the classification model.

The preprocessing pipeline includes:

1. Loading the input image.
2. Converting the image to RGB format.
3. Resizing while preserving the original aspect ratio.
4. Padding the image to 224 × 224 pixels.
5. Applying ImageNet normalization.

This process provides consistent model inputs while minimizing geometric distortion.

## Model Development

### EfficientNet-B0

EfficientNet-B0 is the primary integrated deep learning architecture.

The model is trained using five-fold cross-validation. Each fold produces an independent model checkpoint.

The final prediction is obtained by aggregating the probability outputs of the five models.

### DenseNet121

DenseNet121 is being developed as an additional classification architecture for comparative experimentation.

Its training pipeline includes:
- Five-fold dataset splitting
- Transfer learning with ImageNet-pretrained weights
- Checkpoint management
- Training and validation monitoring
- Classification performance evaluation

**Note:** DenseNet121 is currently under development and is not yet part of the integrated application inference pipeline.

## Explainable Artificial Intelligence (XAI)

To improve the interpretability of model predictions, the system integrates **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

Grad-CAM generates heatmaps that highlight image regions contributing to a model's classification decision.

The current implementation uses the five EfficientNet-B0 models to generate a consensus Grad-CAM visualization.

The visualization includes:
- Original retinal fundus image
- Grad-CAM heatmap
- Heatmap overlay on the original image

Grad-CAM provides a visual explanation of model behavior. It should not be interpreted as a clinically validated anatomical diagnosis.

## Evaluation Metrics

The classification models are evaluated using the following metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall classification correctness |
| Precision | Reliability of positive predictions |
| Sensitivity | Ability to identify glaucoma cases |
| Specificity | Ability to identify healthy cases |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Discrimination capability across thresholds |

Independent evaluation using G1020 is intended to assess generalization to data not used during training or model selection.

Final evaluation results will be reported after completion of the full experimental protocol.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| PyTorch | Deep learning framework |
| Torchvision | Model architectures and image transformations |
| EfficientNet-B0 | Primary classification model |
| DenseNet121 | Additional experimental architecture |
| Grad-CAM | Model explainability |
| FastAPI | Backend REST API |
| React | Frontend development |
| Vite | Frontend development server and build tool |
| Scikit-learn | Model evaluation metrics |
| Pillow | Image processing |
| Matplotlib | Visualization |

## Project Structure

```text
Glaucoma-Detection-System/
│
├── backend/
│   └── app.py
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── docs/
│   └── images/
│       ├── project-banner.png
│       ├── dashboard.png
│       ├── prediction.png
│       ├── gradcam.png
│       └── model-comparison.png
│
├── models/
│   └── [Model checkpoints - not included]
│
├── experiments/
│   └── [Training experiments - not included]
│
├── README.md
├── Run_Project.bat
└── .gitignore
```

## Installation and Execution

### Prerequisites

- Python 3.11 or compatible version
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/maederstgarfr/Glaucoma-Detection-System.git
cd Glaucoma-Detection-System
```

### 2. Backend Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```cmd
.venv\Scripts\activate
```

Install the required Python dependencies according to the project's backend requirements.

### 3. Frontend Setup

```bash
cd frontend
npm ci
```

### 4. Run the Application

Return to the project root and execute:

```cmd
Run_Project.bat
```

The application is configured to run locally.

Default development addresses:

- Frontend: `http://127.0.0.1:5173`
- Backend: `http://127.0.0.1:8000`
- API Status: `http://127.0.0.1:8000/api/status`

**Model checkpoints are not included in this repository.** The trained model files must be placed in the expected local model directory before running inference.

## Repository Contents and Limitations

This repository contains the application source code, frontend implementation, backend API, and model development scripts.

To keep the repository lightweight and respect dataset distribution conditions, the following are not included:

- Original medical image datasets
- Trained model checkpoint files
- Virtual environment and installed dependencies
- Experimental output files

## Future Work

Planned development directions include:

- Completing DenseNet121 five-fold training.
- Integrating additional classification architectures.
- Conducting independent evaluation on G1020.
- Comparing model performance under the same evaluation protocol.
- Improving explainability and visualization.
- Further optimizing inference performance.
- Expanding the application and its reporting capabilities.

## Disclaimer

This project is intended solely for research, educational, and technological development purposes.

It is not a medical device and must not be used as a substitute for professional medical advice, ophthalmological examination, or clinical diagnosis.

## Author

**Glaucoma Detection System**

Deep Learning | Medical Image Analysis | Explainable Artificial Intelligence

---

<p align="center">
  <strong>Advancing AI-assisted retinal image analysis through deep learning and explainable AI.</strong>
</p>
