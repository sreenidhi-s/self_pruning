# Self-Pruning Neural Network (PyTorch)

This project implements a neural network that can **prune itself during training**. Instead of removing weights after training, the model learns which connections are unnecessary and gradually turns them off.

---

## What this project does

- Builds a custom linear layer with learnable gates
- Trains on the CIFAR-10 dataset
- Encourages sparsity using L1 regularization
- Shows how pruning affects accuracy
- Compares results for different lambda values

---

## How it works (simple idea)

Each weight has a gate value between 0 and 1:

- If gate ≈ 1 → connection is active  
- If gate ≈ 0 → connection is pruned  

We use a sigmoid function to convert gate scores into values between 0 and 1.

---

## Loss function

Total loss = classification loss + lambda × sparsity loss

- Classification loss → helps the model learn correctly  
- Sparsity loss → pushes gates toward 0  
- Lambda → controls how aggressive pruning is  

Higher lambda = more pruning, but lower accuracy.

---

## Model structure

- Input: 32×32×3 images (flattened)
- Layers:
  - PrunableLinear (3072 → 512)
  - ReLU
  - PrunableLinear (512 → 10)

---

## Requirements

Install dependencies:
torch
torchvision
matplotlib
