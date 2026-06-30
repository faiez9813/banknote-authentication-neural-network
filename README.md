# Banknote Authentication — Neural Network

A binary classification project that distinguishes genuine from forged banknotes using a custom PyTorch neural network, built and trained from scratch as a first practical application of deep learning fundamentals.

## Overview

This project predicts whether a banknote is genuine or fake based on statistical features extracted from wavelet-transformed images of the notes. It was built to apply neural network theory (forward propagation, backpropagation, gradient descent) in a real, working PyTorch implementation.

## Dataset

- Rows: 1,372 banknote samples
- Features: 4 (Variance, Skewness, Curtosis, and Entropy of wavelet-transformed images)
- Target: Class (0 = Genuine, 1 = Fake)
- Class balance: 55.5% Genuine, 44.5% Fake (well balanced, no special handling required)

## Workflow

1. Exploratory Data Analysis
   - Confirmed class balance
   - Checked correlation with the target: Variance_Wavelet had the strongest relationship (-0.72), followed by Skewness_Wavelet (-0.44); Curtosis and Entropy were much weaker predictors

2. Preprocessing
   - Standard train-test split (80/20, stratified)
   - Applied StandardScaler, since neural networks are sensitive to feature scale just like linear and logistic regression
   - Converted scaled NumPy arrays into PyTorch tensors with the correct shape and dtype for training

3. Model Architecture
   - A simple feedforward network: 4 input features to an 8-neuron hidden layer to a single output neuron
   - ReLU activation in the hidden layer to avoid vanishing gradients
   - Sigmoid activation on the output for binary classification

4. Training
   - Binary Cross-Entropy loss and an SGD optimizer
   - Trained for 200 epochs, with loss decreasing steadily from 0.58 to 0.08, indicating genuine, stable learning rather than erratic or stalled training

5. Evaluation and Prediction Function
   - Evaluated on the held-out test set using precision, recall, F1-score, and ROC-AUC, not just accuracy
   - Built a prediction function that accepts raw feature values, applies the same scaler used during training, and returns a probability and classification, mirroring how this model would be used outside the notebook

## Results

| Metric | Class 0 (Genuine) | Class 1 (Fake) |
|---|---|---|
| Precision | 1.00 | 0.94 |
| Recall | 0.95 | 1.00 |
| F1-Score | 0.97 | 0.97 |

Overall Accuracy: 97% | ROC-AUC: 0.999

## Key Takeaways

- Neural networks require feature scaling for stable gradient-based training, the same principle that applies to logistic regression
- A steadily decreasing loss curve across training, combined with strong and balanced test-set performance, is a meaningful signal that a model has learned a genuine pattern rather than memorizing noise
- Wrapping a trained PyTorch model in a prediction function that reuses the exact same preprocessing pipeline is essential for getting consistent results outside the training notebook

## Tech Stack

- Python, Pandas, NumPy
- PyTorch (nn.Module, autograd, SGD optimizer)
- Scikit-learn (StandardScaler, train_test_split, classification_report, roc_auc_score)

## Files

banknote_neural_network.ipynb: full data preparation, model training, and evaluation notebook

## How to Run

1. Clone this repository
2. Download the Banknote Authentication Dataset from Kaggle/UCI
3. Open the notebook in Jupyter Notebook or Google Colab and update the dataset path
4. Run all cells
