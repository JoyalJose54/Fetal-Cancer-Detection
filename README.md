# FetalScan: Non-Invasive Prenatal Cancer Detection

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-00a393.svg)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)

## 📌 Overview
FetalScan is an AI-powered diagnostic tool designed for non-invasive prenatal cancer detection from ultrasound imagery. Developed as a 3rd-year mini-project, this system leverages a fine-tuned **ResNet-50** deep learning model to classify fetal ultrasound scans into three categories: **Normal**, **Benign**, and **Malignant**.

The backend is built with **FastAPI** to provide a fast, asynchronous RESTful API, and it features integrated **Grad-CAM (Gradient-weighted Class Activation Mapping)** to generate visual heatmaps explaining the model's predictions, thereby enhancing clinical interpretability.

## ✨ Features
- **Accurate AI Classification:** Fine-tuned ResNet-50 architecture engineered to work with ultrasound datasets.
- **Explainable AI (XAI):** Generates Grad-CAM heatmaps overlaid on the original ultrasound to highlight the regions of interest that led to the prediction.
- **FastAPI Backend:** High-performance REST API with asynchronous inference endpoints.
- **Data Imbalance Handling:** Robust training pipeline featuring WeightedRandomSampler and label smoothing to effectively mitigate class imbalance during training.
- **Actionable Insights:** API returns not just probabilities but also integrated clinical risk assessments and recommended actions.

## 📂 Project Structure

```text
📁 Fetal-Cancer-Detection
├── 📄 app.py                        # FastAPI application & model inference/Grad-CAM logic
├── 📄 train.py                      # ResNet-50 training script with data augmentation
├── 📄 Resnet_fineTuning.pth         # Trained deep learning model weights
├── 📄 index.html                    # Frontend interface
├── 📄 Train_Fetal_Model_Colab.ipynb # Jupyter Notebook for training on Google Colab
└── 📄 README.md                     # Project documentation
```

## 🚀 Getting Started

### Prerequisites
Make sure you have Python 3.8+ installed. It's recommended to use a virtual environment.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/JoyalJose54/Fetal-Cancer-Detection.git
   cd Fetal-Cancer-Detection
   ```

2. **Install the required dependencies:**
   ```bash
   pip install fastapi uvicorn torch torchvision pillow numpy opencv-python python-multipart
   ```
   *(Note: For GPU acceleration, ensure you install the CUDA-enabled version of PyTorch).*

### Running the Application

Ensure that your trained `Resnet_fineTuning.pth` model is in the root directory. Then, start the FastAPI server using Uvicorn:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000/`. You can explore the interactive API documentation at:
- **Swagger UI (Interactive Docs):** `http://localhost:8000/docs`
- **ReDoc:** `http://localhost:8000/redoc`

## 🧠 Model Training

If you wish to retrain the model on your own dataset, organize your dataset into `train/` and `validation/` folders, with subdirectories for each class (`benign`, `malignant`, `normal`).

Run the training script:

```bash
python train.py --data_dir path/to/your/dataset --epochs 25 --batch_size 32
```
*This script will automatically detect and handle class imbalances, save the best performing model weights, and output `Resnet_fineTuning.pth` upon completion.*

## 🛠️ API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET`  | `/`        | Serves the frontend `index.html` interface. |
| `GET`  | `/health`  | Returns the health status of the API and model loading state. |
| `GET`  | `/classes` | Returns metadata, descriptions, and recommended clinical actions for each class. |
| `POST` | `/predict` | Accepts a `multipart/form-data` image upload. Returns the predicted class, confidence scores, and base64 encoded Grad-CAM heatmap. |

## 👨‍💻 Contributions & Context
Developed as part of a 3rd-year university mini-project. 

## 📄 License
This project is open-source and available under the [MIT License](LICENSE).

---
*Disclaimer: This software is for educational and research purposes only and should not be used as a primary diagnostic tool without professional medical validation.*
