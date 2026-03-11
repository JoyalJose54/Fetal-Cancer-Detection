<div align="center">

# 🌟 <span style="color:#ff1493">FetalScan</span>: AI-Powered Prenatal Diagnostics 🌟

<img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=250&section=header&text=FetalScan&fontSize=80&fontColor=ffffff&animation=fadeIn&desc=Non-Invasive%20Prenatal%20Cancer%20Detection&descSize=20&descColor=ffffff" alt="FetalScan Header" />

[![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)](https://fastapi.tiangolo.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![HTML5](https://img.shields.io/badge/HTML5-E34F26?style=for-the-badge&logo=html5&logoColor=white)](https://html.com/)

*An innovative 3rd-year university mini-project combining Deep Learning and Healthcare.*

</div>

<br/>

## 🌈 Overview

**FetalScan** is an advanced AI diagnostic tool designed for **non-invasive prenatal cancer detection** from ultrasound imagery. By harnessing the power of a fine-tuned **ResNet-50** deep learning model, it intelligently classifies fetal ultrasound scans into three distinct categories:

🟢 **Normal** | 🟡 **Benign** | 🔴 **Malignant**

The backend is supercharged by **FastAPI** to provide a lightning-fast asynchronous RESTful API, featuring integrated **Grad-CAM** (Gradient-weighted Class Activation Mapping). This creates stunning **visual heatmaps** that explain the AI's reasoning, bringing much-needed transparency to clinical AI.

---

## ✨ Dazzling Features

- 🧠 **Accurate AI Classification:** Fine-tuned ResNet-50 architecture engineered explicitly for prenatal ultrasound imagery.
- 🔍 **Explainable AI (XAI):** Generates beautiful **Grad-CAM heatmaps** overlaid on the original ultrasound to highlight the critical regions of interest.
- ⚡ **Lightning Fast Backend:** High-performance REST API built with FastAPI for sub-second asynchronous inference.
- ⚖️ **Data Imbalance Handling:** Robust training pipeline employing `WeightedRandomSampler` and label smoothing to combat dataset imbalances.
- 💊 **Actionable Clinical Insights:** Beyond just probabilities, the API returns integrated clinical risk assessments and actionable next steps.

---

## 🎨 Project Structure

```text
📁 Fetal-Cancer-Detection
├── 🎨 index.html                    # Beautiful, interactive frontend interface
├── ⚙️ app.py                        # FastAPI application & Grad-CAM logic
├── 🧠 train.py                      # ResNet-50 training script with augmentations
├── 📦 Resnet_fineTuning.pth         # Trained deep learning model weights
├── 📓 Train_Fetal_Model_Colab.ipynb # Jupyter Notebook for Google Colab training
└── 📖 README.md                     # You are reading this right now!
```

---

## 🚀 Getting Started

### 🛠️ Prerequisites
Ensure you have **Python 3.8+** installed. We highly recommend using a virtual environment.

### 📥 Installation

1️⃣ **Clone the magical repository:**
```bash
git clone https://github.com/JoyalJose54/Fetal-Cancer-Detection.git
cd Fetal-Cancer-Detection
```

2️⃣ **Install the powerful dependencies:**
```bash
pip install fastapi uvicorn torch torchvision pillow numpy opencv-python python-multipart
```
*(Pro Tip: For blazing fast GPU acceleration, install the CUDA-enabled version of PyTorch).*

### 🏃 Running the Application

Place your trained `Resnet_fineTuning.pth` model in the root directory. Ignite the FastAPI server:

```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

🌟 The magic happens at: `http://localhost:8000/`

Explore our stunning interactive API documentation:
- 📚 **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- 📖 **ReDoc:** [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🔬 Model Training

Want to train the model on your own dataset? Organize your data into `train/` and `validation/` folders, with magical subdirectories for each class (`benign`, `malignant`, `normal`).

Run the training script simply by:

```bash
python train.py --data_dir path/to/your/dataset --epochs 25 --batch_size 32
```
*The script automatically dynamically balances classes, saves the best weights, and outputs `Resnet_fineTuning.pth`!*

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| 🌐 `GET` | `/` | Serves the stunning frontend `index.html` interface. |
| 🩺 `GET` | `/health` | Returns API health status and model loading state. |
| 📋 `GET` | `/classes` | Returns rich metadata, clinical descriptions, and recommended actions. |
| 📤 `POST` | `/predict` | Accepts an image upload. Returns the class, confidence, and a **base64 encoded Grad-CAM heatmap**. |

---

## 👨‍💻 Context & Contributions

This vibrant project was developed passionately as a **3rd-year university mini-project**, aiming to bridge the gap between artificial intelligence and accessible healthcare diagnostics!

## 📜 License

This project is open-source and delightfully available under the **[MIT License](LICENSE)**.

---
<div align="center">
  <i>Disclaimer: This software is for educational and research purposes only. Not a substitute for professional medical validation.</i>
  <br><br>
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&height=100&section=footer" />
</div>
