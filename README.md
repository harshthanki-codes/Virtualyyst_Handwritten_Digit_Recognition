# Handwritten Digit Recognition (Classical Machine Learning)

## Overview

This project implements a handwritten digit recognition system using classical
machine learning techniques. The goal is to classify grayscale images of digits (0–9)
without using neural networks or pre-trained models.

## Dataset

The MNIST dataset in CSV format was used. Each image is represented as a flattened
28×28 grayscale image (784 features) with corresponding digit labels.

## Models Implemented

- K-Nearest Neighbors (from scratch)
- K-Nearest Neighbors (scikit-learn)
- Support Vector Machine (Linear Kernel)
- Decision Tree Classifier

## Evaluation

Models were evaluated using accuracy and confusion matrices. Misclassified images
were analyzed to understand common error patterns.

## Notes

Due to hardware memory constraints, a representative subset of the dataset was used
for training and evaluation. This approach preserves class diversity while ensuring
efficient experimentation.

## Tools Used

Python, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn
