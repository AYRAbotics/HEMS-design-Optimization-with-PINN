import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import torch
import torch.nn as nn
from ncps.torch import LTC, CfC
import ncps.wirings as wirings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# Physics-Informed Liquid Neural Network (PINN-LNN)
# Phase 1: Fit empirical/physics equation using pure RSM Data
# Phase 2: Apply the equation to LHS Data, calculate residuals, and train an LNN
# Final Prediction: y_pred = RSM_Equation(X) + LNN_Residual(X)
# =============================================================================

def clean_dataframe(df):
    """Clean up column names and fix scientific notation."""
    df.columns = [str(col).strip() for col in df.columns]
    
    # Drop completely empty columns from trailing commas (e.g. Unnamed: 10)
    df = df.loc[:, ~df.columns.str.contains('^Unnamed')]
    
    # Clean up malformed scientific notation like 3.869+06 -> 3.869E+06
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype(str).str.replace(r'(\d)\+(\d)', r'\1E+\2', regex=True)
            df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Fill any remaining NaNs safely
    df.dropna(inplace=True)
    return df

def load_datasets():
    """Loads both the RSM data for fitting the physics equation, and LHS data for LNN."""
    # 1. Load RSM Data
    if not os.path.exists('RSM(HEMSmark1).csv'):
        raise FileNotFoundError("Could not find RSM(HEMSmark1).csv")
        
    df_rsm = pd.read_csv('RSM(HEMSmark1).csv')
    df_rsm.rename(columns={'f(kn) mesh 10': 'Lift', 'Ohm loss': 'OhmLoss'}, inplace=True)
    df_rsm = clean_dataframe(df_rsm)
    print("[OK] Loaded RSM(HEMSmark1).csv for RSM Equation Fitting")

    # 2. Load LHS Data
    if not os.path.exists('LHS(HEMSmark1).csv'):
        raise FileNotFoundError("Could not find LHS(HEMSmark1).csv")
        
    df_lhs = pd.read_csv('LHS(HEMSmark1).csv')
    df_lhs.rename(columns={'Fkn': 'Lift', 'J[A/m^2]': 'J', 'B[mT]MAX': 'B', 'Ohmloss': 'OhmLoss'}, inplace=True)
    df_lhs = clean_dataframe(df_lhs)
    print("[OK] Loaded LHS(HEMSmark1).csv for LNN Machine Learning")
    
    return df_rsm, df_lhs

def augment_features(df):
    # Pre-calculate squared terms for RSM formulation
    df['L2'] = df['L']**2
    df['W2'] = df['W']**2
    df['H2'] = df['H']**2
    df['N2'] = df['N']**2
    df['I2'] = df['I']**2
    df['A2'] = df['A']**2
    return df

# Simple PyTorch Model Wrapper since CfC/LTC layers are technically recurrent (RNN) structures
class LNNRegressorModel(nn.Module):
    def __init__(self, input_size, hidden_units=16):
        super(LNNRegressorModel, self).__init__()
        # Wirings define the neural architecture topology
        wiring = wirings.AutoNCP(hidden_units, 1)  # Automated Liquid Wiring
        self.lnn_layer = CfC(input_size, wiring) # Closed-Form Continuous Layer (SOTA LNN)
        
    def forward(self, x):
        # LNNs expect sequence data e.g. (batch, seq_len, features)
        # For our cross-sectional regression, seq_len = 1
        x = x.unsqueeze(1) 
        out, _ = self.lnn_layer(x)
        # Out shape is (batch, seq_len, 1) -> squeeze to (batch)
        return out.squeeze(1).squeeze(-1) 

def train_lnn(X_train, y_train, epochs=300):
    model = LNNRegressorModel(input_size=X_train.shape[1], hidden_units=20)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.float32)

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        preds = model(X_t)
        loss = criterion(preds, y_t)
        loss.backward()
        optimizer.step()
        
    return model

def predict_lnn(model, X):
    model.eval()
    X_t = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        preds = model(X_t)
    return preds.numpy()

def main():
    print("=============================================================")
    print("   PINN-LNN: Physics-Informed LNN using RSM & LHS Data       ")
    print("=============================================================\n")

    # Load Data
    df_rsm, df_lhs = load_datasets()
    
    df_rsm = augment_features(df_rsm)
    df_lhs = augment_features(df_lhs)
    
    targets = ['Lift', 'J', 'B', 'OhmLoss']
    
    use_sqrt = [True, False, False, False]
    X_cols = ['L', 'W', 'H', 'N', 'I', 'A']

    metrics_list = []

    for target, is_sqrt in zip(targets, use_sqrt):
        if target not in df_rsm.columns or target not in df_lhs.columns:
            print(f"[*] Target {target} missing from datasets. Skipping.")
            continue
            
        print(f"\n[{target}] ==============================================")
        print(f"Starting PINN-LNN Process for {target}...")
        
        actual_target = target
        if is_sqrt:
            print(f" -> Applying Square Root Transformation on {target}")
            df_rsm[f'{target}_sqrt'] = np.sqrt(df_rsm[target])
            df_lhs[f'{target}_sqrt'] = np.sqrt(df_lhs[target])
            actual_target = f'{target}_sqrt'
            
        # ---------------------------------------------------------------------
        # 1. RSM Base Model (The 'Physics' Equation) - TRAINED ON RSM DATA
        # ---------------------------------------------------------------------
        formula = (f"{actual_target} ~ L + W + H + N + I + A + "
                   f"L:W + L:H + L:N + L:I + L:A + "
                   f"W:H + W:N + W:I + W:A + "
                   f"H:N + H:I + H:A + "
                   f"N:I + N:A + I:A + "
                   f"L2 + W2 + H2 + N2 + I2 + A2")
                   
        rsm_model = smf.ols(formula=formula, data=df_rsm).fit()
        print(f" -> Phase 1: RSM Model Fitted (Fit R² = {rsm_model.rsquared:.4f})")
        
        # ---------------------------------------------------------------------
        # 2. Extract Residuals on LHS DATA
        # ---------------------------------------------------------------------
        rsm_preds_lhs = rsm_model.predict(df_lhs)
        residuals_lhs = df_lhs[actual_target] - rsm_preds_lhs
        
        X_lhs = df_lhs[X_cols].values
        
        # Scale inputs 
        scaler_X = StandardScaler()
        X_lhs_scaled = scaler_X.fit_transform(X_lhs)
        
        # Scale target residuals as well (critical for LNN stability)
        scaler_y = StandardScaler()
        res_scaled = scaler_y.fit_transform(residuals_lhs.values.reshape(-1, 1)).flatten()

        (X_train, X_test, 
         res_train, res_test, 
         rsm_train, rsm_test, 
         y_train, y_test) = train_test_split(
            X_lhs_scaled, res_scaled, rsm_preds_lhs.values, df_lhs[actual_target].values, 
            test_size=0.2, random_state=42
        )
        
        # ---------------------------------------------------------------------
        # 3. LNN on Residuals - TRAINED ON LHS DATA
        # ---------------------------------------------------------------------
        print(" -> Phase 2: Training Liquid Neural Network (CfC) on LHS Residuals...")
        lnn_model = train_lnn(X_train, res_train, epochs=350)
        
        res_pred_train_sc = predict_lnn(lnn_model, X_train)
        res_pred_test_sc = predict_lnn(lnn_model, X_test)
        
        # Inverse transform the LNN predictions
        res_pred_train = scaler_y.inverse_transform(res_pred_train_sc.reshape(-1, 1)).flatten()
        res_pred_test = scaler_y.inverse_transform(res_pred_test_sc.reshape(-1, 1)).flatten()

        # ---------------------------------------------------------------------
        # 4. Final Physics-Informed Prediction
        # ---------------------------------------------------------------------
        final_train_pred = rsm_train + res_pred_train
        final_test_pred = rsm_test + res_pred_test
        
        if is_sqrt:
            y_train_orig = y_train**2
            final_train_pred_orig = final_train_pred**2
            y_test_orig = y_test**2
            final_test_pred_orig = final_test_pred**2
            rsm_test_orig = rsm_test**2
            
            rsm_test_r2 = r2_score(y_test_orig, rsm_test_orig)
            pinn_train_r2 = r2_score(y_train_orig, final_train_pred_orig)
            pinn_test_r2 = r2_score(y_test_orig, final_test_pred_orig)
            pinn_test_rmse = np.sqrt(mean_squared_error(y_test_orig, final_test_pred_orig))
            rsm_test_rmse = np.sqrt(mean_squared_error(y_test_orig, rsm_test_orig))
            
            disp_true = y_test_orig
            disp_pred = final_test_pred_orig
            disp_base = rsm_test_orig
        else:
            rsm_test_r2 = r2_score(y_test, rsm_test)
            pinn_train_r2 = r2_score(y_train, final_train_pred)
            pinn_test_r2 = r2_score(y_test, final_test_pred)
            pinn_test_rmse = np.sqrt(mean_squared_error(y_test, final_test_pred))
            rsm_test_rmse = np.sqrt(mean_squared_error(y_test, rsm_test))
            
            disp_true = y_test
            disp_pred = final_test_pred
            disp_base = rsm_test

        range_val = disp_true.max() - disp_true.min()
        rsm_test_nrmse = rsm_test_rmse / range_val if range_val > 0 else 0
        pinn_test_nrmse = pinn_test_rmse / range_val if range_val > 0 else 0

        print(f"  Results for {target} ------------------------")
        print(f"    Base RSM (LHS Test) R²  : {rsm_test_r2:.4f}")
        print(f"    PINN-LNN (LHS Train) R² : {pinn_train_r2:.4f}")
        print(f"    PINN-LNN (LHS Test) R²  : {pinn_test_r2:.4f}")
        print(f"    PINN-LNN (LHS Test) RMSE: {pinn_test_rmse:.4f}")
        
        metrics_list.append({
            'Target': target,
            'RSM_Test_R2': rsm_test_r2,
            'PINN_Test_R2': pinn_test_r2,
            'RSM_Test_NRMSE': rsm_test_nrmse,
            'PINN_Test_NRMSE': pinn_test_nrmse
        })

        # ---------------------------------------------------------------------
        # 5. Visual Testing
        # ---------------------------------------------------------------------
        plt.figure(figsize=(7, 6))
        plt.scatter(disp_true, disp_base, color='gray', alpha=0.5, marker='x', label='Base RSM Preds')
        plt.scatter(disp_true, disp_pred, color='navy', alpha=0.8, edgecolor='violet', label='PINN-LNN Preds')
        
        min_val = min(disp_true.min(), disp_pred.min(), disp_base.min())
        max_val = max(disp_true.max(), disp_pred.max(), disp_base.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect Fit')
        
        plt.title(f'PINN-LNN Predictions vs True Values: {target}\n(LHS Test R² = {pinn_test_r2:.4f})')
        plt.xlabel(f'True {target}')
        plt.ylabel(f'Predicted {target}')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.savefig(f'PINN_LNN_vs_Actual_{target}.png', dpi=300)
        plt.close()
        
    print("\n=============================================================")
    print(" SUMMARY OF METRICS")
    print("=============================================================")
    metrics_df = pd.DataFrame(metrics_list)
    print(metrics_df.to_string(index=False))
    
    # ---------------------------------------------------------------------
    # 6. Plotting Accuracy & Error Bar Charts
    # ---------------------------------------------------------------------
    print("\n -> Generating Accuracy and Error Bar Charts for LNN...")
    
    target_labels = metrics_df['Target'].tolist()
    rsm_r2 = metrics_df['RSM_Test_R2'].tolist()
    pinn_r2 = metrics_df['PINN_Test_R2'].tolist()
    rsm_nrmse = metrics_df['RSM_Test_NRMSE'].tolist()
    pinn_nrmse = metrics_df['PINN_Test_NRMSE'].tolist()
    
    x = np.arange(len(target_labels))
    width = 0.35

    # --- 1. Accuracy (R2) Chart ---
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar(x - width/2, rsm_r2, width, label='Base RSM (Test R²)', color='steelblue')
    rects2 = ax.bar(x + width/2, pinn_r2, width, label='PINN-LNN (Test R²)', color='navy')

    ax.set_ylabel('R² Score (Higher is Better)')
    ax.set_title('Accuracy Comparison: Base RSM vs PINN-LNN')
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    min_r2 = min(min(rsm_r2), min(pinn_r2))
    y_min_plot = max(-2.0, min_r2 - 0.5) if min_r2 < 0 else 0
    ax.set_ylim(y_min_plot, 1.25)
    
    def autolabel_r2(rects):
        for rect in rects:
            height = rect.get_height()
            label_y = height + 0.02 if height >= 0 else height - 0.1
            ax.annotate(f'{height:.2f}',
                        xy=(rect.get_x() + rect.get_width() / 2, label_y),
                        xytext=(0, 3 if height >= 0 else -10),
                        textcoords="offset points",
                        ha='center', va='bottom' if height >= 0 else 'top', fontsize=9, rotation=0)
    
    autolabel_r2(rects1)
    autolabel_r2(rects2)

    fig.tight_layout()
    plt.savefig('PINN_LNN_Accuracy_BarChart.png', dpi=300)
    plt.close()

    # --- 2. Error (NRMSE) Chart ---
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1_err = ax.bar(x - width/2, rsm_nrmse, width, label='Base RSM (Test NRMSE)', color='indianred')
    rects2_err = ax.bar(x + width/2, pinn_nrmse, width, label='PINN-LNN (Test NRMSE)', color='rebeccapurple')

    ax.set_ylabel('Normalized RMSE (Lower is Better)')
    ax.set_title('Error Comparison: Base RSM vs PINN-LNN (NRMSE)')
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels)
    ax.legend(loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    max_height = max(max(rsm_nrmse), max(pinn_nrmse))
    ymax = min(max_height * 1.2, 5.0) 
    ax.set_ylim(0, ymax)

    def autolabel_err(rects):
        for rect in rects:
            height = rect.get_height()
            label_y = min(height, ymax - 0.05)
            ax.annotate(f'{height:.3f}',
                        xy=(rect.get_x() + rect.get_width() / 2, label_y),
                        xytext=(0, 3),  
                        textcoords="offset points",
                        ha='center', va='bottom', fontsize=9)

    autolabel_err(rects1_err)
    autolabel_err(rects2_err)

    fig.tight_layout()
    plt.savefig('PINN_LNN_Error_BarChart.png', dpi=300)
    plt.close()

    print("\nDone! Visualizations saved to your directory.")

if __name__ == "__main__":
    main()
