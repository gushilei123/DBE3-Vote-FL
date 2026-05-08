# 🛡️Federated Learning via SignSGD

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat-square&logo=PyTorch&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)
![Status: Active](https://img.shields.io/badge/Status-Active-success.svg?style=flat-square)

This repository contains the official PyTorch implementation for experiments on Independent and Identically Distributed (IID) and Non-IID data in Federated Learning (FL). The codebase specifically explores the complex interplay and trade-offs between **communication compression** (using SignSGD) and **adversarial robustness** against backdoor attacks.

## 🌟 Overview

Federated Learning allows multiple clients to collaboratively train a global model without sharing their raw local data. However, transmitting dense gradients is communication-heavy, and the global model is vulnerable to malicious clients injecting backdoor attacks. 

This repository implements various defenses and compression baselines on **MNIST** and **CIFAR-10**, featuring our robust aggregation algorithm: **DBE3-Vote**.

## 🚀 Implemented Algorithms & Baselines

To comprehensively evaluate our method, we compare it against various aggregation rules, compression schemes, and attack scenarios. You can find the standalone implementation for each algorithm inside the `algorithms/` directory.

### Our Proposed Method
* 🔥 **DBE3-Vote**: Our core defense mechanism. It dynamically adjusts client weights and selection probabilities to balance communication compression with robust aggregation against backdoor attacks.

### Defenses under Compression (Quantization)
* **SignSGD-MV**: Standard SignSGD combined with Majority Vote (MV) aggregation.
* **SignSGD-FD**: SignSGD with frequency-dependent weighted updates. The weight for each node is calculated precisely as $w_i = \ln(\frac{p_i}{1-p_i})$, ensuring gradients are weighted mathematically according to the theoretical design rather than using probability-based selection.
* **SAGA-MV**: Variance reduction technique (SAGA) combined with Majority Vote aggregation under quantization.

### Baselines (Upper & Lower Bounds)
* **Original (Compression, No Attack)**: Standard SignSGD aggregation in a clean, attack-free environment. This serves as the target upper bound for compressed algorithms.
* **NoQuant-Clean (No Compression, No Attack)**: Full-precision gradient aggregation without any malicious attacks. This represents the absolute optimal model performance.
* **NoQuant-FullGrad (No Defense, No Compression)**: Full-precision gradient aggregation under backdoor attacks without any defense mechanism. This highlights the raw vulnerability of the model to the injected triggers.

## 📂 Repository Structure

```text
DBE3-Vote-FL/
├── algorithms/             # Standalone implementations
│   ├── CIFAR-10-iid
│   ├── CIFAR-10-Noniid
│   ├── Minist-iid
│   ├── Minist-Noniid
├── utils/                  # Helper scripts
│   └── plot_all_accuracy_smoothed.py # Generates combined accuracy curves
└── README.md