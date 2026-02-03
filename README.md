# Real-Time Handwriting Recognition using TensorFlow and Raspberry Pi

## Overview

This project implements an end-to-end handwriting recognition system that captures live video and performs real-time digit classification. By deploying a Convolutional Neural Network (CNN) on a Raspberry Pi, the system bridges the gap between theoretical deep learning and practical, physical-world interaction.

## Performance Summary

* 
**Accuracy:** The model was trained on the MNIST dataset and demonstrates high accuracy in recognizing handwritten digits.


* 
**Latency:** Near-instantaneous response time (~10ms between frames) ensures a smooth data pipeline and low-latency inference.


* 
**Confidence Feedback:** The system provides real-time confidence scores, with clear digits typically exceeding 90% and ambiguous inputs dropping below 20% to signal uncertainty.



## System Architecture

* 
**Hardware:** Raspberry Pi 5, Sense HAT (8x8 LED Matrix), and a USB Camera.


* 
**Deep Learning Model:** A CNN architecture featuring convolutional layers, max-pooling, and dropout for classification.


* **Input Pipeline:**
1. Capture video frame via OpenCV.


2. Preprocess frame (Grayscale, 28x28 Resizing, Normalization).


3. Execute inference using TensorFlow/Keras.


4. Display the predicted digit instantly on the Sense HAT LED matrix.





## Key Software Components

* 
`MINST.ipynb`: Script for training the CNN model and evaluating performance.


* 
`camera3.py`: The main application script for real-time video capture and continuous inference on the Raspberry Pi.


* 
`final_project.h5`: The pre-trained model file containing optimized weights for digit recognition.



---

**Course:** CPE 4903

**Author:** Anthony Nguyen
