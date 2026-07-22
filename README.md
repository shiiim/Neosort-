# Neosort-
NeoSort: Adaptive Vision-Based Sorting Robot addresses key limitations of conventional automated object sorting systems by introducing an adaptive, low-cost, and offline-capable vision-based solution.
🚀 Key Features

- 🧠 **Few-Shot Learning**
  - Add new object categories using only 10–20 sample images.

- 🔄 **User-Reconfigurable Classification**
  - Introduce new categories without retraining the CNN model.

- 📷 **Vision-Based Object Recognition**
  - Uses OpenCV for camera capture and image processing.

- 🧬 **CNN Feature Extraction**
  - Frozen MobileNetV2 extracts visual feature embeddings.

- 🎯 **KNN Classification**
  - Uses feature embeddings for lightweight and flexible classification.

- 💾 **Feature Storage**
  - Stores extracted feature embeddings and category labels for classifier updates.

- 🗑️ **Configurable Bin Mapping**
  - Users can map recognized object categories to specific sorting bins.

- 🤖 **Autonomous Robotic Sorting**
  - Controls a 4-DOF robotic arm with a servo-actuated gripper.

- 📡 **MQTT Communication**
  - Raspberry Pi communicates with the ESP32 for robotic control.

- 🌐 **Web-Based Interface**
  - Provides interfaces for training, bin configuration, and system monitoring.

- 📶 **On-Device Inference**
  - AI inference runs locally on the Raspberry Pi 5 without requiring cloud connectivity.

- 📊 **Real-Time Monitoring**
  - Provides live system status and camera feed monitoring.

---

## 🎯 Project Objectives

The main objectives of NeoSort are:

1. Develop a flexible object sorting system using computer vision and few-shot learning.
2. Enable users to add new object categories using a small number of training samples.
3. Use a frozen CNN feature extractor to avoid expensive deep learning model retraining.
4. Implement KNN-based classification for rapid category updates.
5. Perform AI inference locally on a Raspberry Pi 5.
6. Integrate computer vision with a robotic pick-and-place mechanism.
7. Provide configurable object-to-bin mapping.
8. Develop a web-based interface for system configuration and monitoring.
9. Enable real-time communication between the Raspberry Pi and ESP32 using MQTT.

---

## 🏗️ System Architecture

The system consists of four major layers:

### 1. User Layer

Provides web-based interfaces for interacting with the system.

- Training Interface
- Bin Mapping Interface
- Monitoring Dashboard

### 2. Compute Layer

Runs on the Raspberry Pi 5 and handles AI processing, vision, communication, and robotic decision-making.

- Video Capture
- Object Detection
- MobileNetV2 Feature Extractor
- Feature Store
- KNN Classifier
- Classification Results
- Bin Lookup Table
- Motion Controller
- MQTT Client
- WebSocket Server
- MJPEG Streaming

### 3. Communication Layer

Handles communication between the Raspberry Pi 5 and ESP32.

- MQTT

### 4. Hardware Layer

Contains the physical components of the robotic sorting system.

- Camera
- Raspberry Pi 5
- ESP32
- 4-DOF Robotic Arm
- Servo Motors
- Servo-Actuated Gripper
- Sorting Bins

---

