SWAT-TCN Hybrid Framework for Nonpoint Source Pollution Modeling
Overview
This repository contains the source code and computational scripts for the hybrid SWAT-TCN (Temporal Convolutional Network) framework presented in our paper: "Reducing Uncertainty in Modeling Agricultural Nonpoint Source Pollution Using a Hybrid SWAT and TCN in Semiarid Regions".

The framework is designed to mitigate the deep uncertainty and systematic structural errors inherent in standard physically-based hydrological models (like SWAT) when simulating extreme events, peak flows, and sediment/nutrient dynamics in complex semi-arid watersheds.

The code evaluates and compares four machine learning/deep learning algorithms acting as physics-aware residual correctors:

TCN (Temporal Convolutional Networks)

LSTM (Long Short-Term Memory)

RF (Random Forest)

GB (Gradient Boosting)

Features
Custom Evaluation Metrics: Includes Kling-Gupta Efficiency (KGE), RMSE, MAE, and R-squared.

Physics-Informed Deep Learning: Uses SWAT-simulated fluxes (Surface Runoff, Lateral Flow, Groundwater, etc.) as predictors.

Interpretable AI (SHAP): Integrates Shapley Additive exPlanations to quantify the physical feature importance and eliminate the "black-box" nature of the ML models.

Dilated Causal Convolutions: Implements a custom TCN architecture designed to capture long-range hydrological memory effects (e.g., antecedent soil moisture lags and first-flush phenomena).

Prerequisites
To run this framework, you need Python 3.8+ and the following libraries:

tensorflow (>= 2.4.0)

scikit-learn

shap

pandas

numpy

matplotlib

seaborn

You can install the dependencies via pip:
pip install tensorflow scikit-learn shap pandas numpy matplotlib seaborn

Usage
1.  Data Preparation: To run the scripts, you need the input data (`sediment.xlsx` and `stream.xlsx`) located in the root directory containing the baseline SWAT simulated outputs and observed field data. As stated in the Data Availability section of the manuscript, the original dataset is available from the corresponding author upon reasonable request. Researchers can also format their own SWAT outputs to match the script's input structure.
2.  Execution: Run the main script to start the training, validation, and error-correction process by running: 
python main.py
3. Outputs: The script will automatically generate a `/GitHub_Outputs` directory containing:
    *   Comparative time-series plots for extreme event analysis.
    *   SHAP summary plots for model interpretability.
    *   Excel files containing the complete evaluation metrics (`model_performance_full.xlsx`) and hybrid corrected predictions.

Execution: Run the main script to start the training, validation, and error-correction process by running: python main.py

Outputs: The script will automatically generate a /GitHub_Outputs directory containing:

Comparative time-series plots for extreme event analysis.

SHAP summary plots for model interpretability.

Excel files containing the complete evaluation metrics (model_performance_full.xlsx) and hybrid corrected predictions.

Citation
If you utilize this code or framework in your research, please cite our corresponding paper published in Scientific Reports.

License
This project is licensed under the MIT License - see the LICENSE file for details.