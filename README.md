# Glaucoma Detection System
### An AI-Powered System for Automated Glaucoma Detection from Retinal Fundus Images

<p align="center">
  <img src="docs/images/project-banner.png" alt="Glaucoma Detection System Banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c?logo=pytorch" alt="PyTorch">
  <img src="https://img.shields.io/badge/React-Vite-61dafb?logo=react" alt="React">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi" alt="FastAPI">
  <img src="https://img.shields.io/badge/Task-Binary%20Classification-purple" alt="Binary Classification">
  <img src="https://img.shields.io/badge/Explainability-Grad--CAM-orange" alt="Grad-CAM">
</p>

---

## Overview

Glaucoma is a progressive eye disease that can cause irreversible vision loss if it is not detected and managed in its early stages. Automated analysis of retinal fundus images using deep learning offers a promising approach to supporting glaucoma screening and clinical decision-making.

The **Glaucoma Detection System** is an AI-powered application designed to classify retinal fundus images into two categories:

- **Healthy (Class 0)**
- **Glaucoma (Class 1)**

The system uses deep learning models to analyze retinal fundus images and estimate the probability of glaucoma. It also integrates Grad-CAM visualization to highlight image regions that contribute to the model's predictions.

The project combines model development, evaluation, explainability, and a web-based interface into a unified application.

> **Important:** This system is developed for academic and research purposes. It is not a medical device and must not be used as a substitute for professional ophthalmological examination.

---

## Key Features

- Binary classification of retinal fundus images.
- EfficientNet-B0-based five-fold ensemble prediction.
- Image preprocessing with aspect-ratio preservation and padding.
- Probability scores for healthy and glaucoma classes.
- Grad-CAM-based visual explanations.
- Interactive web interface for image submission and prediction.
- FastAPI backend for model inference.
- React and Vite frontend.
- Independent evaluation on a held-out dataset.
- Model comparison and performance analysis.

---

## Application Screenshots

### Dashboard

<p align="center">
  <img src="docs/images/dashboard.png" alt="Application Dashboard" width="90%">
</p>

### Glaucoma Prediction

<p align="center">
  <img src="docs/images/prediction.png" alt="Glaucoma Prediction Result" width="90%">
</p>

### Grad-CAM Explainability

<p align="center">
  <img src="docs/images/gradcam.png" alt="Grad-CAM Visualization" width="90%">
</p>

### Model Comparison

<p align="center">
  <img src="docs/images/model-comparison.png" alt="Model Performance Comparison" width="90%">
</p>

---

## System Architecture

The application follows a client-server architecture consisting of three main components:

1. **Frontend:** A web-based interface developed using React and Vite.
2. **Backend:** A REST API developed with FastAPI to handle image uploads, preprocessing, model inference, and Grad-CAM generation.
3. **Deep Learning Models:** PyTorch-based classification models used for glaucoma prediction.

### Prediction Workflow

1. The user uploads a retinal fundus image.
2. The backend receives and validates the image.
3. The image is converted to RGB and preprocessed.
4. The processed image is passed to the five EfficientNet-B0 fold models.
5. The individual model outputs are combined to produce an ensemble prediction.
6. Class probabilities and the predicted label are returned.
7. Grad-CAM generates a visual explanation of the prediction.
8. The frontend displays the classification result and visualization.

---

## Dataset Information

The project uses publicly available retinal fundus image datasets.

| Dataset | Purpose | Usage |
|---|---|---|
| ACRIMA | Model development | Training and validation |
| PAPILA | Model development | Training and validation |
| G1020 | Independent evaluation | Held-out testing |
| ORIGA | Additional available dataset | Not included in the current training workflow |

### Dataset Preparation

The current training workflow uses definite diagnostic labels from ACRIMA and PAPILA.

- Total images used: **1,125**
- Healthy images: **642**
- Glaucoma images: **483**
- PAPILA suspect cases excluded: **68**

The G1020 dataset is kept separate from the training and validation process and is intended for independent evaluation.

PAPILA images are split at the patient level to prevent images belonging to the same patient from appearing in both training and validation subsets.

---

## Image Preprocessing

All input images undergo a consistent preprocessing pipeline before being passed to the classification models.

The main preprocessing steps include:

1. Loading the retinal fundus image.
2. Converting the image to RGB format.
3. Resizing while preserving the original aspect ratio.
4. Padding the resized image to obtain a square input.
5. Normalizing image channels using ImageNet mean and standard deviation.

**Model input size:** 224 × 224 pixels.

This preprocessing pipeline provides a consistent input format for the deep learning architectures.

---

## Deep Learning Models

### 1. EfficientNet-B0 — Primary Integrated Model

EfficientNet-B0 is the primary classification architecture currently integrated into the application.

The implemented model uses a five-fold ensemble strategy:

- Five independently trained fold models.
- Patient-level separation for PAPILA during cross-validation.
- Individual probability estimation from each fold.
- Aggregation of predictions to obtain the final ensemble output.

The ensemble approach is intended to improve prediction robustness and reduce dependence on a single trained model.

### 2. DenseNet121 — Additional Model Under Development

DenseNet121 is being developed as an additional classification architecture for comparative experimentation.

Its training workflow includes five-fold training and validation. However, DenseNet121 is not yet integrated into the application's inference pipeline.

Therefore, the current application uses the EfficientNet-B0 ensemble for its predictions.

---

## Explainable Artificial Intelligence (XAI)

To improve the interpretability of model predictions, the system incorporates **Gradient-weighted Class Activation Mapping (Grad-CAM)**.

Grad-CAM generates a heatmap that highlights image regions contributing to the model's prediction.

The current implementation supports:

- Grad-CAM visualization for the EfficientNet-B0 architecture.
- Heatmap generation for the five-fold ensemble.
- Overlaying activation maps on the original fundus image.
- Displaying the resulting visualization in the web interface.

Grad-CAM provides visual insight into model behavior. However, highlighted regions should not be interpreted as definitive clinical evidence or anatomical segmentation.

---

## Evaluation Metrics

The classification models are evaluated using standard binary classification metrics:

| Metric | Description |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Precision | Proportion of predicted glaucoma cases that are correct |
| Sensitivity (Recall) | Ability to identify glaucoma cases |
| Specificity | Ability to identify healthy cases |
| F1-Score | Harmonic mean of precision and recall |
| ROC-AUC | Ability to distinguish between the two classes |

The evaluation process considers both classification performance and the balance between sensitivity and specificity.

No final independent G1020 performance results are reported here until that evaluation has been completed.

---

## Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Model Architectures | EfficientNet-B0, DenseNet121 |
| Image Processing | Pillow, torchvision |
| Explainable AI | Grad-CAM |
| Backend | FastAPI |
| Frontend | React |
| Frontend Build Tool | Vite |
| API Communication | REST API |
| Version Control | Git and GitHub |

---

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
│   │   ├── assets/
│   │   ├── App.jsx
│   │   ├── App.css
│   │   ├── index.css
│   │   └── main.jsx
│   ├── package.json
│   └── vite.config.js
│
├── docs/
│   └── images/
│       ├── dashboard.png
│       ├── prediction.png
│       ├── gradcam.png
│       ├── model-comparison.png
│       └── project-banner.png
│
├── experiments/                 # Local experimental outputs
├── models/                      # Local model checkpoints
├── datasets/                    # Local datasets
│
├── analyze_predictions.py
├── check_data_leakage.py
├── evaluate_papila.py
├── prepare_densenet_dataset.py
├── train_densenet_5fold_resume.py
├── train_papila.py
├── train_papila_validation.py
├── train_papila_validation_v3.py
├── validate_datasets.py
│
├── download_densenet_weights.py
├── Run_Project.bat
├── README.md
└── .gitignore
```

**Note:** Dataset files, trained model checkpoints, virtual environments, and experimental outputs are stored locally and are excluded from the Git repository through `.gitignore`.

---

## Installation and Setup

### Prerequisites

Make sure the following software is installed:

- Python 3.10 or later
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/maederstgarfr/Glaucoma-Detection-System.git
cd Glaucoma-Detection-System
```

### 2. Set Up the Python Environment

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows:

```cmd
.venv\Scripts\activate
```

Install the backend dependencies required by the project:

```bash
pip install torch torchvision fastapi uvicorn pillow numpy python-multipart
```

### 3. Configure Model Checkpoints

Place the five trained EfficientNet-B0 fold checkpoints in the model directory expected by the backend.

The trained checkpoints are not included in this repository.

### 4. Start the Backend

From the project root:

```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

The backend API will be available at:

```text
http://127.0.0.1:8000
```

API status endpoint:

```text
http://127.0.0.1:8000/api/status
```

### 5. Start the Frontend

Open a separate terminal:

```bash
cd frontend
npm install
npm run dev -- --host 127.0.0.1
```

The frontend will be available at:

```text
http://127.0.0.1:5173
```

### 6. Run the Application

Open the frontend URL in your browser and upload a retinal fundus image to obtain a classification result and Grad-CAM visualization.

On Windows, the `Run_Project.bat` launcher can also be used to start the application.

---

## Current Development Status

| Component | Status |
|---|---|
| EfficientNet-B0 five-fold training | Implemented |
| EfficientNet-B0 ensemble inference | Integrated |
| Image preprocessing | Implemented |
| FastAPI backend | Implemented |
| React frontend | Implemented |
| Grad-CAM visualization | Integrated |
| PAPILA patient-level split | Implemented and verified |
| DenseNet121 five-fold training | In progress |
| DenseNet121 application integration | Not yet implemented |
| Independent G1020 evaluation | Planned |

---

## Limitations

- The system performs binary classification and does not provide disease staging.
- The prediction depends on the quality and characteristics of the input image.
- Dataset characteristics may affect generalization to external populations.
- Grad-CAM visualizations provide approximate explanations and do not establish clinical causality.
- DenseNet121 is not currently part of the deployed inference pipeline.
- The system has not been clinically validated.

---

## Future Work

Potential directions for further development include:

- Completing DenseNet121 five-fold training.
- Integrating DenseNet121 into the application.
- Conducting independent evaluation using G1020.
- Comparing the performance of different architectures.
- Improving model calibration and generalization.
- Expanding explainability and visualization capabilities.
- Optimizing inference speed and application performance.
- Evaluating the system on additional publicly available datasets.

---

## Research and Academic Purpose

This project is developed as an academic research project focused on applying deep learning techniques to retinal fundus image analysis for glaucoma detection.

The implementation aims to combine automated classification, model evaluation, and explainable AI within an interactive software application.

## Disclaimer

This software is intended exclusively for educational and research purposes. It is not designed, approved, or validated for clinical diagnosis, treatment decisions, or medical use.

Any medical interpretation must be performed by qualified healthcare professionals.

---

## Author

Developed as an academic project in the field of Artificial Intelligence and Medical Image Analysis.

**GitHub Repository:**  
https://github.com/maederstgarfr/Glaucoma-Detection-System
