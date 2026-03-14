import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

# =============================================================================
# Physics-Informed Neural Network (PINN) / Physics-Informed ANN
# Phase 1: Fit empirical/physics equation using pure RSM Data
# Phase 2: Apply the equation to LHS Data, calculate residuals, and train ANN
# Final Prediction: y_pred = RSM_Equation(X) + ANN_Residual(X)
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
    """Loads both the RSM data for fitting the physics equation, and LHS data for the ANN."""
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
    print("[OK] Loaded LHS(HEMSmark1).csv for ANN Machine Learning")
    
    return df_rsm, df_lhs

def augment_features(df):
    # Pre-calculate squared terms for RSM formulation (avoid patsy naming clashes)
    df['L2'] = df['L']**2
    df['W2'] = df['W']**2
    df['H2'] = df['H']**2
    df['N2'] = df['N']**2
    df['I2'] = df['I']**2
    df['A2'] = df['A']**2
    return df

def main():
    print("=============================================================")
    print("   PINN-ANN: Physics-Informed ANN using RSM & LHS Data       ")
    print("=============================================================\n")

    # Load Data
    df_rsm, df_lhs = load_datasets()
    
    df_rsm = augment_features(df_rsm)
    df_lhs = augment_features(df_lhs)
    
    targets = ['Lift', 'J', 'B', 'OhmLoss']
    
    # Square Root Transformation applied for Lift based on earlier scripts
    use_sqrt = [True, False, False, False]
    
    # Input Predictors
    X_cols = ['L', 'W', 'H', 'N', 'I', 'A']

    metrics_list = []

    for target, is_sqrt in zip(targets, use_sqrt):
        if target not in df_rsm.columns or target not in df_lhs.columns:
            print(f"[*] Target {target} missing from one of the datasets. Skipping.")
            continue
            
        print(f"\n[{target}] ==============================================")
        print(f"Starting PINN-ANN Process for {target}...")
        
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
        rsm_r2_fit = rsm_model.rsquared
        print(f" -> Phase 1: RSM Model Fitted on RSM.csv (Fit R² = {rsm_r2_fit:.4f})")
        
        # ---------------------------------------------------------------------
        # 2. Extract Residuals on LHS DATA
        # ---------------------------------------------------------------------
        # Determine the base predictions on the LHS dataset using the RSM model built on the RSM dataset
        rsm_preds_lhs = rsm_model.predict(df_lhs)
        
        # Calculate residuals on the LHS dataset
        residuals_lhs = df_lhs[actual_target] - rsm_preds_lhs
        
        # Prepare inputs for ML portion (ANN)
        X_lhs = df_lhs[X_cols].values
        
        # Scale inputs (critical for Artificial Neural Networks)
        scaler = StandardScaler()
        X_lhs_scaled = scaler.fit_transform(X_lhs)
        
        # Train-Test Split (80% Train, 20% Test) to validate PINN framework ON LHS DATA
        (X_train, X_test, 
         res_train, res_test, 
         rsm_train, rsm_test, 
         y_train, y_test) = train_test_split(
            X_lhs_scaled, residuals_lhs.values, rsm_preds_lhs.values, df_lhs[actual_target].values, 
            test_size=0.2, random_state=42
        )
        
        # ---------------------------------------------------------------------
        # 3. ANN on Residuals - TRAINED ON LHS DATA
        # ---------------------------------------------------------------------
        print(" -> Phase 2: Training Artificial Neural Network (MLP) on LHS Residuals...")
        # Using a robust Multi-Layer Perceptron (ANN) architecture
        ann = MLPRegressor(
            hidden_layer_sizes=(100, 50, 25), # 3 hidden layers
            activation='relu',
            solver='adam',
            alpha=0.001,           # L2 penalty
            batch_size='auto',
            learning_rate='adaptive',
            max_iter=2000,         # Plenty of epochs for convergence
            early_stopping=False,
            random_state=42
        )
        ann.fit(X_train, res_train)
        
        # Predict the residuals using ANN
        res_pred_train = ann.predict(X_train)
        res_pred_test = ann.predict(X_test)
        
        # ---------------------------------------------------------------------
        # 4. Final Physics-Informed Prediction
        # ---------------------------------------------------------------------
        # Predict_Final = Predict_RSM + Predict_ANN
        final_train_pred = rsm_train + res_pred_train
        final_test_pred = rsm_test + res_pred_test
        
        # Inverse transform if necessary
        if is_sqrt:
            y_train_orig = y_train**2
            final_train_pred_orig = final_train_pred**2
            y_test_orig = y_test**2
            final_test_pred_orig = final_test_pred**2
            rsm_test_orig = rsm_test**2
            
            # Recalculate Base test scores purely for comparison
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
        print(f"    PINN-ANN (LHS Train) R² : {pinn_train_r2:.4f}")
        print(f"    PINN-ANN (LHS Test) R²  : {pinn_test_r2:.4f}")
        print(f"    PINN-ANN (LHS Test) RMSE: {pinn_test_rmse:.4f}")
        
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
        
        # Plot Base RSM predictions
        plt.scatter(disp_true, disp_base, color='gray', alpha=0.5, marker='x', label='Base RSM Preds')
        
        # Plot Final PINN predictions
        plt.scatter(disp_true, disp_pred, color='crimson', alpha=0.8, edgecolor='k', label='PINN-ANN Preds')
        
        # Perfect prediction line
        min_val = min(disp_true.min(), disp_pred.min(), disp_base.min())
        max_val = max(disp_true.max(), disp_pred.max(), disp_base.max())
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', label='Perfect Fit')
        
        plt.title(f'PINN-ANN Predictions vs True Values: {target}\n(LHS Test R² = {pinn_test_r2:.4f})')
        plt.xlabel(f'True {target}')
        plt.ylabel(f'Predicted {target}')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plot_name = f'PINN_ANN_vs_Actual_{target}.png'
        plt.savefig(plot_name, dpi=300)
        plt.close()
        
    print("\n=============================================================")
    print(" SUMMARY OF METRICS")
    print("=============================================================")
    metrics_df = pd.DataFrame(metrics_list)
    print(metrics_df.to_string(index=False))
    
    # ---------------------------------------------------------------------
    # 6. Plotting Accuracy & Error Bar Charts
    # ---------------------------------------------------------------------
    print("\n -> Generating Accuracy and Error Bar Charts for ANN...")
    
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
    rects2 = ax.bar(x + width/2, pinn_r2, width, label='PINN-ANN (Test R²)', color='crimson')

    ax.set_ylabel('R² Score (Higher is Better)')
    ax.set_title('Accuracy Comparison: Base RSM vs PINN-ANN')
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Dynamic y-limit calculation, clip negative values heavily so it doesn't break the chart visually because of OhmLoss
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
    plt.savefig('PINN_ANN_Accuracy_BarChart.png', dpi=300)
    plt.close()

    # --- 2. Error (NRMSE) Chart ---
    fig, ax = plt.subplots(figsize=(10, 6))
    rects1_err = ax.bar(x - width/2, rsm_nrmse, width, label='Base RSM (Test NRMSE)', color='indianred')
    rects2_err = ax.bar(x + width/2, pinn_nrmse, width, label='PINN-ANN (Test NRMSE)', color='purple')

    ax.set_ylabel('Normalized RMSE (Lower is Better)')
    ax.set_title('Error Comparison: Base RSM vs PINN-ANN (NRMSE)')
    ax.set_xticks(x)
    ax.set_xticklabels(target_labels)
    ax.legend(loc='upper left')
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Calculate max height but cap it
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
    plt.savefig('PINN_ANN_Error_BarChart.png', dpi=300)
    plt.close()

    print("\nDone! Visualizations saved to your directory.")

if __name__ == "__main__":
    main()
