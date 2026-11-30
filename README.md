# Deep Learning Assignment 2 – Image Classifiers

## Overview
This project compares a k-Nearest Neighbor classifier implemented from scratch using NumPy with a CNN implemented using PyTorch on the CIFAR-10 dataset.

## Installation

`pip install -r requirements.txt`

## Execution
Open `demo.ipynb` using Jupyter Notebook, VS Code, or Google Colab and run all cells.

## Results

| Model | Test Accuracy | Internet Image Accuracy |
|---|---:|---:|
| k-NN | 34.01% | 40% |
| CNN | 75.90% | 80% |

The optimal k value obtained through five-fold cross-validation is 5.

## Documentation
The PDF report contains the mathematical derivations, implementation details, experimental results, and model comparison.