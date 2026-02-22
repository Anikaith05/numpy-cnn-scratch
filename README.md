# Custom CNN from Scratch (NumPy Only)

## Problem Statement
Implement an image classification model using Convolutional Neural Networks (CNN) from scratch without using high-level frameworks like TensorFlow or PyTorch. The goal is to understand the underlying mathematics of convolution, pooling, and backpropagation.

## Dataset
- **Name:** Sklearn Digits Dataset (subset of MNIST)
- **Description:** 8x8 pixel grayscale images of handwritten digits (0-9).
- **Size:** ~1797 samples.

## Model Architecture
1. **Input Layer:** 8x8 Grayscale Image
2. **Convolution Layer:** - 8 Filters of size 3x3
   - Stride: 1
   - Output: 6x6x8
3. **Max Pooling Layer:**
   - Size: 2x2
   - Output: 3x3x8
4. **Softmax (Fully Connected) Layer:**
   - Flattened Input: 72 nodes
   - Output: 10 nodes (probabilities for digits 0-9)

## Implementation Details
- **Libraries:** NumPy (Matrix operations), Streamlit (UI), OpenCV (Image processing for UI).
- **Logic:** Manually implemented forward propagation (convolutions) and backward propagation (gradients) using the chain rule.

## How to Run
1. Install dependencies:
   ```bash
   pip install numpy pandas scikit-learn streamlit opencv-python