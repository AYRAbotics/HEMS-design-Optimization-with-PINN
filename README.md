# Physics-Informed ML Models for HEMS Optimization

This repository contains advanced machine learning pipelines for predicting the performance of High-efficiency Electromagnetic Systems (HEMS) across four key target variables:
- **Lift** (Mechanical Force)
- **J** (Current Density)
- **B** (Magnetic Flux)
- **OhmLoss** (Ohmic Heating/Power Loss)

## Overview of Models

The framework uses a **Hybrid Physics-Informed (PINN)** approach:
1. **Phase 1 (Physics Equation):** Fits an empirical equation using standard Response Surface Methodology (RSM) derived entirely from statistical mechanics on `RSM(HEMSmark1).csv`.
2. **Phase 2 (ML Residual Mapping):** Trains various state-of-the-art machine learning models to map the highly chaotic, non-linear error residuals (the difference between mathematical reality and the base RSM equation) using a randomized Latin Hypercube sampling grid: `LHS(HEMSmark1).csv`.

## The 4 Architectures Implemented:

### 1. PINN-XGBoost (`log_trans_pinn_xgboost.py`)
- **Best Use Case:** `Lift` (0.996 R²) and `B` Flux (0.914 R²)
- **Why:** The Gradient Boosting decision trees expertly handled the highly non-linear, but discrete mathematical bounds of the HEMS geometry, severely outperforming probabilstic models on Magnetic Flux specifically.

### 2. PINN-LNN (`log_trans_pinn_lnn.py`)
- **Best Use Case:** `OhmLoss` (0.749 Transformed R²)
- **Why:** Liquid Neural Networks (developed by MIT) use closed-form continuous time (CfC) layers. Because Ohmic Heating ($I^2R$) follows an aggressive exponential curve spanning 24 orders of magnitude, the continuous differential equations inside the Liquid Neural Net structure were the absolute best at stabilizing and modeling the extreme thermal decay map.

### 3. PINN-GPR (`log_trans_pinn_gbr.py`)
- Uses Gaussian Process Regressors to apply a continuous probabilistic safety map to the residuals. Excellent all-rounder, narrowly beating XGBoost to second place on OhmLoss (0.693 R²).

### 4. PINN-ANN (`log_trans_pinn_ANN.py`)
- Uses a Deep Multi-Layer Perceptron (100, 50, 25 dense layers) to apply standard deep-learning gradient mappings. Solid performance across the board.

## Technical Nuances
- **Zero-Value Physics Hardware:** All `log_trans` scripts automatically sever any ML training lines attempting to calculate `OhmLoss` where Current (`I`) is equal to exactly `0`, inherently teaching the ML to respect the $P=I^2R$ power law constraint.
- **Log10 Stabilization:** Due to datasets carrying physical bounds spanning `10^-18` up to `10^6` Watts, exponential targets are shifted to `$log_{10}(y+1e^{-10})$` during model training to preserve variance analysis without massive nominal-error explosions.
