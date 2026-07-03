# AI Study Focus Monitor

An AI-powered study monitoring system that uses Computer Vision to detect drowsiness and track user focus during study sessions in real time.

## Features

- Real-time eye tracking using webcam
- Eye Aspect Ratio (EAR) based drowsiness detection
- Automatic sleep alert with repeating alarm notifications
- Blink counting and eye closure duration monitoring
- Study session timer
- Sleep event tracking
- Focus score calculation
- Real-time facial landmark detection using MediaPipe Face Mesh

## Tech Stack

- Python
- OpenCV
- MediaPipe
- SciPy
- Winsound
- Computer Vision

## How It Works

The system uses MediaPipe Face Mesh to detect facial landmarks and calculates the Eye Aspect Ratio (EAR) from eye landmarks. When the eyes remain closed for a predefined duration, the system identifies drowsiness and triggers an alert sound to regain user attention.

## Run the Project

```bash
pip install -r requirements.txt
python sleep_detection.py
