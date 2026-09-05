<div align="center">
  
# 🚦 Traffic Congestion Detector

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

**Real-time Traffic Congestion Detection and Analysis using YOLOv8**

</div>

<br>

## 🌟 Overview

The **Traffic Congestion Detector** is a robust, web-based AI application that analyzes traffic density from both images and videos. Utilizing a fine-tuned **YOLOv8m** object detection model, it identifies various types of vehicles, calculates the **Passenger Car Unit (PCU)** score, and intelligently classifies the overall traffic congestion level as `LOW`, `MEDIUM`, or `HIGH`. 

The beautiful and interactive user interface is built with **Streamlit**, featuring custom modern aesthetics, metric cards, and downloadable annotated media.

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

| Technology | Purpose |
|------------|---------|
| **Python** | Core Programming Language |
| **Streamlit** | Web Application Framework and UI |
| **YOLOv8 (Ultralytics)** | State-of-the-art Object Detection Model |
| **OpenCV** | Image & Video Processing |
| **NumPy & Pillow** | Array and Image Manipulations |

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

## 🧠 Model & Weights

The application loads a custom-trained model: `best_v2_yolov8m.pt`. This model is specifically optimized for traffic monitoring scenarios.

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
  <b>Built with ❤️ using Streamlit and YOLOv8</b>
</div>
