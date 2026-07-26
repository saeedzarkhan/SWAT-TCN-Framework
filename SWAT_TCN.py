import os
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ML and Metrics
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import shap

# Deep Learning
import tensorflow as tf
from tensorflow.keras.layers import Input, Conv1D, Add, Dense, Dropout, Activation, LSTM, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.callbacks import EarlyStopping

warnings.filterwarnings('ignore')
tf.random.set_seed(42)
np.random.seed(42)

print("====================================================================")
print("  SWAT-AI Hybrid Framework: Residual Uncertainty Reduction  ")
print("  Models: SWAT-TCN, SWAT-LSTM, SWAT-RF, SWAT-GB             ")
print("====================================================================")

# ----------------------------------------------------------------------
# 1. Custom Evaluation Metric (KGE)
# ----------------------------------------------------------------------
def calculate_kge(obs, sim):
    """
    Calculates Kling-Gupta Efficiency (KGE)
    """
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / (np.std(obs) + 1e-8)
    beta = np.mean(sim) / (np.mean(obs) + 1e-8)
    kge = 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)
    return kge

# ----------------------------------------------------------------------
# 2. Deep Learning Architectures (TCN & LSTM)
# ----------------------------------------------------------------------
def tcn_residual_block(x, dilation_rate, nb_filters, kernel_size, dropout_rate=0.1):
    prev_x = x
    conv1 = Conv1D(filters=nb_filters, kernel_size=kernel_size,
                   dilation_rate=dilation_rate, padding='causal', activation='relu')(x)
    conv1 = Dropout(dropout_rate)(conv1)
    
    conv2 = Conv1D(filters=nb_filters, kernel_size=kernel_size,
                   dilation_rate=dilation_rate, padding='causal', activation='relu')(conv1)
    conv2 = Dropout(dropout_rate)(conv2)
    
    if prev_x.shape[-1] != nb_filters:
        prev_x = Conv1D(filters=nb_filters, kernel_size=1, padding='same')(prev_x)
        
    res = Add()([prev_x, conv2])
    return Activation('relu')(res)

def build_tcn_model(input_shape, nb_filters=64, kernel_size=3, dilations=[1, 2, 4, 8, 16, 32], dropout_rate=0.1):
    """
    Builds TCN model using hyperparameters from Table 4 of the manuscript.
    """
    inputs = Input(shape=input_shape)
    x = inputs
    
    for d in dilations:
        x = tcn_residual_block(x, dilation_rate=d, nb_filters=nb_filters,
                               kernel_size=kernel_size, dropout_rate=dropout_rate)
        
    x = Conv1D(filters=1, kernel_size=1)(x)
    outputs = x[:, -1, :] 
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

def build_lstm_model(input_shape):
    """
    Builds LSTM model using hyperparameters from Table 4 of the manuscript.
    """
    inputs = Input(shape=input_shape)
    x = LSTM(64, return_sequences=True)(inputs)
    x = Dropout(0.2)(x)
    x = LSTM(64, return_sequences=False)(x)
    x = Dropout(0.2)(x)
    outputs = Dense(1)(x)
    
    model = Model(inputs=inputs, outputs=outputs)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001), loss='mse')
    return model

# ----------------------------------------------------------------------
# 3. Feature Engineering & Sequence Preparation
# ----------------------------------------------------------------------
def create_sequences(X_data, y_data, seq_length=6):
    X_seq, y_seq = [], []
    for i in range(len(X_data) - seq_length):
        X_seq.append(X_data[i:i + seq_length])
        y_seq.append(y_data[i + seq_length])
    return np.array(X_seq), np.array(y_seq)

# ----------------------------------------------------------------------
# 4. Data Loading 
# ----------------------------------------------------------------------
def load_and_preprocess_data():
    print(" Loading input data from Excel files...")
    # Add your path handling here. Ensure the Excel files match the features
    # mentioned in Table 3 of the manuscript (Precip, SURO, LATQ, GW_Q, SW).
    try:
        sed_data = pd.read_excel('sediment.xlsx', sheet_name='sed')
        no3_data = pd.read_excel('sediment.xlsx', sheet_name='NO3')
        po3_data = pd.read_excel('sediment.xlsx', sheet_name='PO3')
        stream_data = pd.read_excel('stream.xlsx')
    except Exception as e:
        print(f" Error loading excel files: {e}")
        return None

    n_rows = min(len(sed_data)-1, len(no3_data)-1, len(stream_data)-1)
    
    dates = [datetime(2001, 1, 1) + timedelta(days=30*i) for i in range(n_rows)]
    
    df = pd.DataFrame({
        'Date': dates,
        'Obs_Sediment': pd.to_numeric(sed_data.iloc[1:n_rows+1, 3], errors='coerce').values,
        'SWAT_Sediment': pd.to_numeric(sed_data.iloc[1:n_rows+1, 2], errors='coerce').values,
        'Obs_NO3': pd.to_numeric(no3_data.iloc[1:n_rows+1, 2], errors='coerce').values,
        'SWAT_NO3': pd.to_numeric(no3_data.iloc[1:n_rows+1, 1], errors='coerce').values,
        'Obs_PO3': pd.to_numeric(po3_data.iloc[1:n_rows+1, 2], errors='coerce').values,
        'SWAT_PO3': pd.to_numeric(po3_data.iloc[1:n_rows+1, 1], errors='coerce').values,
        'Obs_Stream': pd.to_numeric(stream_data.iloc[1:n_rows+1, 1], errors='coerce').values,
        'SWAT_Stream': pd.to_numeric(stream_data.iloc[1:n_rows+1, 3], errors='coerce').values
    }).dropna().reset_index(drop=True)
    
    return df

# ----------------------------------------------------------------------
# 5. Main Training and Evaluation Loop
# ----------------------------------------------------------------------
def main():
    df = load_and_preprocess_data()
    if df is None: return

    os.makedirs('GitHub_Outputs/figures', exist_ok=True)
    os.makedirs('GitHub_Outputs/shap_plots', exist_ok=True)
    
    variables = ['Sediment', 'NO3', 'PO3', 'Stream']
    seq_length = 6 
    metrics_summary = []
    results_df = df.copy()

    for var in variables:
        print(f"\n[{var}] Processing Variable...")
        obs = df[f'Obs_{var}'].values
        swat = df[f'SWAT_{var}'].values
        residuals = obs - swat
        
        # Calculate Original SWAT Metrics
        metrics_summary.append({
            'Variable': var, 'Model': 'SWAT_Original',
            'R2': round(r2_score(obs, swat), 4),
            'RMSE': round(np.sqrt(mean_squared_error(obs, swat)), 4),
            'MAE': round(mean_absolute_error(obs, swat), 4),
            'KGE': round(calculate_kge(obs, swat), 4)
        })

        # --- Feature Preparation (In practice, append variables from Table 3 here) ---
        df['Month'] = pd.to_datetime(df['Date']).dt.month
        feature_names = [f'SWAT_{var}', 'Seasonality_Index']
        features = np.column_stack([swat, np.sin(2 * np.pi * df['Month'] / 12.0)])
        
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        
        X_scaled = scaler_X.fit_transform(features)
        y_scaled = scaler_y.fit_transform(residuals.reshape(-1, 1)).flatten()
        
        X_seq, y_seq = create_sequences(X_scaled, y_scaled, seq_length=seq_length)
        
        # Train / Test Split (Chronological 70/30 or 80/20 as per paper)
        split = int(len(X_seq) * 0.7)
        X_train, X_test = X_seq[:split], X_seq[split:]
        y_train, y_test = y_seq[:split], y_seq[split:]
        
        # Flatten sequences for Classic ML models (RF, GB)
        X_train_flat = X_train.reshape(X_train.shape[0], -1)
        X_test_flat = X_test.reshape(X_test.shape[0], -1)
        
        # ------------------------------------------------------------------
        # Model Definitions (Hyperparameters from Table 4)
        # ------------------------------------------------------------------
        models = {
            'RF': RandomForestRegressor(n_estimators=200, max_depth=20, min_samples_split=5, random_state=42),
            'GB': GradientBoostingRegressor(n_estimators=300, max_depth=4, learning_rate=0.01, loss='squared_error', random_state=42),
            'LSTM': build_lstm_model(input_shape=(seq_length, X_seq.shape[2])),
            'TCN': build_tcn_model(input_shape=(seq_length, X_seq.shape[2]))
        }
        
        swat_aligned = swat[seq_length:]
        obs_aligned = obs[seq_length:]
        
        # ------------------------------------------------------------------
        # Training and Evaluation
        # ------------------------------------------------------------------
        plt.figure(figsize=(12, 6))
        dates_aligned = df['Date'].iloc[seq_length:]
        plt.plot(dates_aligned, obs_aligned, label='Observed', color='black', linewidth=2, zorder=5)
        plt.plot(dates_aligned, swat_aligned, label='SWAT Original', color='#E74C3C', linestyle='--', linewidth=1.5)
        
        for name, model in models.items():
            print(f"   Training {name}...")
            
            if name in ['RF', 'GB']:
                model.fit(X_train_flat, y_train)
                pred_res_scaled = model.predict(X_seq.reshape(X_seq.shape[0], -1))
            else: # Deep Learning
                early_stop = EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True)
                model.fit(X_train, y_train, validation_data=(X_test, y_test),
                          epochs=100, batch_size=32, verbose=0, callbacks=[early_stop])
                pred_res_scaled = model.predict(X_seq, verbose=0).flatten()
            
            # Inverse transform and create hybrid prediction
            pred_res = scaler_y.inverse_transform(pred_res_scaled.reshape(-1, 1)).flatten()
            hybrid_pred = swat_aligned + pred_res
            results_df.loc[seq_length:, f'Hybrid_{name}_{var}'] = hybrid_pred
            
            # Save Metrics
            metrics_summary.append({
                'Variable': var, 'Model': f'Hybrid_SWAT_{name}',
                'R2': round(r2_score(obs_aligned, hybrid_pred), 4),
                'RMSE': round(np.sqrt(mean_squared_error(obs_aligned, hybrid_pred)), 4),
                'MAE': round(mean_absolute_error(obs_aligned, hybrid_pred), 4),
                'KGE': round(calculate_kge(obs_aligned, hybrid_pred), 4)
            })
            
            # Add to time series plot
            alpha = 0.9 if name == 'TCN' else 0.4
            plt.plot(dates_aligned, hybrid_pred, label=f'Hybrid {name}', alpha=alpha, linewidth=1.5)

            # --- SHAP Interpretability for Random Forest ---
            if name == 'RF':
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X_test_flat)
                
                plt.figure(figsize=(8, 6))
                # Create mock feature names based on sequence length for the plot
                flat_feature_names = [f"{feat}_lag{lag}" for lag in range(seq_length, 0, -1) for feat in feature_names]
                shap.summary_plot(shap_values, X_test_flat, feature_names=flat_feature_names, show=False)
                plt.title(f'SHAP Feature Importance: {var} (Random Forest)')
                plt.tight_layout()
                plt.savefig(f'GitHub_Outputs/shap_plots/SHAP_{var}.png', dpi=300)
                plt.close()

        # Save Main Time Series Plot
        plt.title(f'Multi-Model Hybrid Performance Comparison: {var}', fontsize=14, fontweight='bold')
        plt.xlabel('Date')
        plt.ylabel(var)
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(f'GitHub_Outputs/figures/{var}_hybrid_comparison.png', dpi=300)
        plt.close()

    # Save Results
    summary_df = pd.DataFrame(metrics_summary)
    summary_df.to_excel('GitHub_Outputs/model_performance_full.xlsx', index=False)
    results_df.to_excel('GitHub_Outputs/hybrid_predictions_full.xlsx', index=False)
    
    print("\n Execution completed successfully!")
    print(" Outputs, SHAP plots, and metrics saved in: GitHub_Outputs/")

if __name__ == "__main__":
    main()