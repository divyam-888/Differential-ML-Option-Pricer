# Differential Machine Learning (DML) for Options Pricing

This repository outlines the mathematical architecture and neural network design for a high-performance options pricing and calibration engine under the **Heston Stochastic Volatility Model**. 

By unifying risk-neutral pricing theory, Fourier inversion, and Differential Machine Learning (DML) via PyTorch, this engine bypasses the computational bottlenecks of traditional finite difference PDE solvers and Monte Carlo simulations.

> **Note:** The source code for this project is currently private. The detailed presentation, mathematical proofs, and system architecture are provided in the attached `Deep_Derivative_Pricing_Architecture.pdf`.

## ⚙️ System Architecture & Pipeline

The project is divided into two distinct computational pipelines:

### 1. The Data Engine (Ground-Truth Generation)
Standard numerical simulations (like Euler-Maruyama) are computationally prohibitive for generating large, dense datasets. Instead, we utilized **Transform Methods** to generate exact continuous ground-truth prices:
* **Characteristic Functions:** Leveraged the affine nature of the Heston model to extract its characteristic function.
* **Fourier Inversion:** Implemented Lipton’s Formula (utilizing a normalized quadratic denominator to prevent numerical instability near the origin) to evaluate the integral over the complex plane.
* **Latin Hypercube Sampling (LHS):** Deployed LHS to efficiently distribute the parameter grid ($\kappa, \theta, \sigma, \rho, v_0$), allowing for the rapid generation of 16,000 highly-representative sample paths and analytical Greeks.

### 2. The Twin Network (Differential ML Core)
Standard Deep Learning maps $(S, v, t) \to V$ by minimizing price errors ($MSE_{price}$), which often results in jagged, arbitrage-violating Greeks (derivatives). To enforce arbitrage-free PDE geometry, we implemented a **Twin Network** architecture using PyTorch.

* **Network Specifications:** Feed-Forward Neural Network (FFNN) consisting of 4 hidden layers (50 neurons each), initialized via Kaiming Initialization for deep gradient stability.
* **Activation Function:** Exclusively utilized **Softplus** activations. Standard ReLU is mathematically fatal for derivative pricing, as its second derivative is zero, which permanently destroys the calculation of Gamma ($\Gamma$).
* **PyTorch Autograd Mechanics:** During the forward pass, the network predicts the option price. During the backward pass (`torch.autograd.grad` with `create_graph=True`), the network analytically computes the sensitivities ($\partial V / \partial x_i$).
* **Differential Loss Function:** The network is explicitly penalized for failing to match the analytical Greeks, acting as a massive mathematical regularizer:
  
  $Loss = MSE_{price} + \lambda \sum MSE_{Greeks}$

## 🚀 Performance & Results

By forcing the neural network to learn the slope of the pricing function alongside the price itself, the DML architecture yielded massive efficiency gains over standard Deep Learning and traditional PDE solvers:

* **Extreme Data Efficiency:** Reduced the required training dataset size by **90%** (achieving superior out-of-sample accuracy with only 16,000 samples compared to the 100,000 required by standard ML).
* **Rapid Calibration Latency:** Reduced Heston model calibration time from **20 minutes** (via traditional FFT optimizers) to **20 seconds**—a **61x speedup**.

## 📚 Attached Documentation
* `Deep_Derivative_Pricing_Architecture.pdf`: Full slide deck covering the transition from Stochastic Differential Equations (Itô's Lemma, Girsanov's Theorem, Feynman-Kac) to the final PyTorch DML implementation.
