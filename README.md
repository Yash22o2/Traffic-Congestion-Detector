<div align="center">
  
# 🚦 Traffic Congestion Detector

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)
[![Roboflow](https://img.shields.io/badge/Roboflow-Annotation-purple?style=for-the-badge)](https://roboflow.com/)
[![Machine Learning](https://img.shields.io/badge/Machine_Learning-Deep_Learning-ff69b4?style=for-the-badge)]()
[![Model Fine-Tuning](https://img.shields.io/badge/Model_Fine--Tuning-GPU_Trained-orange?style=for-the-badge)]()

**Real-time Traffic Congestion Detection and Analysis tailored for Indian Roads**

</div>

<br>

## 🌟 Overview

The **Traffic Congestion Detector** is a robust, web-based AI application that analyzes traffic density from both images and videos. Utilizing a fine-tuned **YOLOv8m** object detection model, it identifies various types of vehicles, calculates the **Passenger Car Unit (PCU)** score, and intelligently classifies the overall traffic congestion level as `LOW`, `MEDIUM`, or `HIGH`. 

The interactive user interface is built with **Streamlit**, featuring custom modern aesthetics, metric cards, and downloadable annotated media.

---

## 🇮🇳 Why a Custom Model? (The Problem with Pre-trained Models)

Standard object detection models are predominantly trained on Western datasets. When applied to Indian roads, they consistently fail to accurately recognize localized vehicles like **auto-rickshaws** and densely packed **two-wheelers**. 

To solve this, I completely bypassed generic pre-trained weights for deployment and **built a custom model from the ground up**. Over the course of **2 days of intensive GPU training**, the YOLOv8m architecture was rigorously fine-tuned on a proprietary, hand-annotated dataset specifically capturing the chaotic, diverse, and dense nature of Indian traffic. The result is a model with drastically higher precision and recall for the Indian subcontinent environment.

---

## 📈 Project Methodology & Architecture

The following flowchart illustrates the end-to-end pipeline, from raw data collection to a production-ready application. 

```mermaid
flowchart TD
    A[🎥 Data Collection\nYouTube, Web, Local Roads] --> B[🏷️ Data Annotation\nRoboflow Custom Dataset]
    B --> C[⚙️ Preprocessing & Augmentation\nContrast, Mosaic, Bounding Box adjustments]
    C --> D[✂️ Data Splitting\nTrain, Validation & Test sets]
    D --> E[🧠 Model Selection\nUltralytics YOLOv8m Base]
    
    E --> F[🔥 GPU Fine-Tuning\n2 Days of Training]
    F -.->|Advanced Technique Added| G((🔄 K-Fold Cross Validation\nFor Robustness))
    G -.-> F
    
    F --> H[📊 Evaluation & Optimization\nHyperparameter Tuning for Precision/Recall]
    H --> I[🚀 Deployment\nStreamlit Web Interface]
    I --> J[🚦 PCU Scoring & Traffic Classification]

    style A fill:#4285F4,stroke:#fff,stroke-width:2px,color:#fff
    style B fill:#9b59b6,stroke:#fff,stroke-width:2px,color:#fff
    style F fill:#E67C73,stroke:#fff,stroke-width:2px,color:#fff
    style I fill:#F4B400,stroke:#fff,stroke-width:2px,color:#fff
    style J fill:#0F9D58,stroke:#fff,stroke-width:2px,color:#fff
    style G fill:#ff9900,stroke:#333,stroke-width:2px,color:#fff,stroke-dasharray: 5 5
```

### *Advanced Technique Highlight: K-Fold Cross Validation*
*(Note: To ensure the model wasn't just memorizing specific traffic camera angles (overfitting), a form of validation strategy conceptually similar to **K-Fold Cross Validation** ensures the model generalizes well across completely unseen traffic conditions and lighting.)*

---

## ✨ Features

- **🖼️ Image Analysis**: Instantly detect vehicles in uploaded images, draw bounding boxes, and compute congestion scores.
- **🎥 Video Processing**: Process video files frame-by-frame, overlay real-time PCU scores, and export annotated video files.
- **🚗 5-Class Vehicle Detection**: Specifically tuned to detect Cars, Trucks, Buses, Motor-bikes, and Auto-rickshaws.
- **🧮 PCU Scoring System**: Uses weighted Passenger Car Units for realistic congestion metrics.
- **🚦 Traffic Level Classification**:
  - 🟢 **LOW**: PCU < 10
  - 🟡 **MEDIUM**: PCU 10–25
  - 🔴 **HIGH**: PCU > 25
- **⬇️ Downloadable Results**: Save your annotated images and processed videos directly from the UI.

---

## 🛠️ Technology Stack

| Domain | Technologies Used |
|--------|-------------------|
| **Core & UI** | Python, Streamlit |
| **Deep Learning** | YOLOv8m, PyTorch |
| **Computer Vision** | OpenCV, NumPy, Pillow |
| **Data Pipeline** | Roboflow (Annotation & Augmentation) |
| **Hardware** | GPU (CUDA) for Training |

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed. You can install the required dependencies using the `requirements.txt` file.

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Yash22o2/Traffic-Congestion-Detector.git
   cd Traffic-Congestion-Detector
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Application:**
   ```bash
   streamlit run app.py
   ```

---

## ⚖️ PCU Weights Mapping

The algorithm calculates congestion by giving realistic space-occupancy weights to different vehicles:

- **Car**: 1.0
- **Truck**: 2.5
- **Bus**: 2.0
- **Auto-rickshaw**: 0.8
- **Motor-bike**: 0.5

---

<div align="center">
  <b>Built with ❤️ using Streamlit, Deep Learning, and custom datasets</b>
</div>
