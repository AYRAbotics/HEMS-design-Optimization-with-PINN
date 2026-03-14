import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
import pickle
import matplotlib.pyplot as plt

# =============================================================
# HEMS RSM ANALYSIS (6 Parameters, Full Quadratic Model)
# MULTIPLE TARGETS: f(kn) mesh 10, J, B, Ohm loss
# =============================================================

def main():
    print("=============================================================")
    print(" HEMS RSM ANALYSIS (6 Parameters, Full Quadratic Model)")
    print(" MULTIPLE TARGETS: Lift, J, B, Ohm loss")
    print("=============================================================\n")

    # ------------------ STEP 1: Load Data ------------------
    try:
        data = pd.read_csv('RSM(HEMSmark1).csv')
    except FileNotFoundError:
        print("Error: Could not find 'RSM(HEMSmark1).csv'. Please check the path.")
        return

    print("Original Column Names in File:")
    print(list(data.columns))

    # Rename response columns to standard identifiers based on exact names in the CSV
    # The columns are likely: L, W, H, N, I, A, f(kn) mesh 10, J, B, Ohm loss,,
    rename_dict = {
        'f(kn) mesh 10': 'Lift',
        'Ohm loss': 'OhmLoss'
    }
    data.rename(columns=rename_dict, inplace=True)
    
    # Strip any potential leading/trailing spaces in column names
    data.columns = [str(col).strip() for col in data.columns]
    
    expected_vars = ['L', 'W', 'H', 'N', 'I', 'A', 'Lift', 'J', 'B', 'OhmLoss']
    
    # Ensure predictor and target columns exist
    for var in expected_vars:
        if var not in data.columns:
            print(f"Warning: Expected column '{var}' not found in data.")
            
    # Filter only the columns we need to avoid trailing empty commas
    df = data[expected_vars].copy()
    print("\nData Loaded and Column Names Fixed ✅")
    print(df.head())

    # ------------------ STEP 2: Loop Through Each Target -----------------
    targets = ['Lift', 'J', 'B', 'OhmLoss']
    
    # Define whether to use Square Root Transformation for each target.
    # Kept True for Lift based on original code, False for others.
    use_sqrt = [True, False, False, False] 
    models_dict = {}
    r2_scores = []
    rmse_scores = []
    nrmse_scores = []

    for target, is_sqrt in zip(targets, use_sqrt):
        actual_target = target
        print('\n=============================================================')
        print(f'                 ANALYZING RESPONSE: {target}')
        print('=============================================================')
        
        if is_sqrt:
            print(f"Applying Square Root Transformation for {target}")
            df[f'{target}_sqrt'] = np.sqrt(df[target])
            actual_target = f'{target}_sqrt'
            
        # Create squared terms manually to avoid Patsy 'I()' function namespace clash with column 'I'
        df['L2'] = df['L']**2
        df['W2'] = df['W']**2
        df['H2'] = df['H']**2
        df['N2'] = df['N']**2
        df['I2'] = df['I']**2
        df['A2'] = df['A']**2
            
        # Formula for Full Quadratic RSM. 
        formula = (f"{actual_target} ~ L + W + H + N + I + A + "
                   f"L:W + L:H + L:N + L:I + L:A + "
                   f"W:H + W:N + W:I + W:A + "
                   f"H:N + H:I + H:A + "
                   f"N:I + N:A + I:A + "
                   f"L2 + W2 + H2 + N2 + I2 + A2")
               
        model = smf.ols(formula=formula, data=df).fit()
        models_dict[target] = model
        
        print("RSM Model Fitted ✅")
        print("================ MODEL SUMMARY ================")
        print(model.summary())
        
        try:
            # Type 2 ANOVA Table
            anova_tbl = sm.stats.anova_lm(model, typ=2)
            print("================ ANOVA TABLE =================")
            print(anova_tbl)
        except Exception as e:
            print(f"Could not compute ANOVA table: {e}")
            
        # -------- R² Stats --------
        r2 = model.rsquared
        r2_adj = model.rsquared_adj
        rmse = np.sqrt(model.mse_resid)
        
        # Calculate Normalized RMSE (NRMSE)
        target_range = df[actual_target].max() - df[actual_target].min()
        nrmse = rmse / target_range if target_range != 0 else 0
        
        r2_scores.append(r2)
        nrmse_scores.append(nrmse)
        print(f"\nR² = {r2:.4f}")
        print(f"Adj R² = {r2_adj:.4f}")
        print(f"RMSE = {rmse:.4f}")
        print(f"NRMSE = {nrmse:.4f}")
        
        # -------- PRESS & Predicted R² --------
        infl = model.get_influence()
        hat_diag = infl.hat_matrix_diag
        resids = model.resid
        target_mean = df[actual_target].mean()
        
        # PRESS calculation
        press = np.sum((resids / (1 - hat_diag))**2)
        
        # Total Sum of Squares and Predicted R2
        tss = np.sum((df[actual_target] - target_mean)**2)
        r2_pred = 1 - (press / tss)
        
        print(f"PRESS = {press:.4f}")
        print(f"Predicted R² = {r2_pred:.4f}")
        
        # -------- VIF --------
        print("=========== VIF TABLE ===========")
        X = model.model.exog
        vif_data = pd.DataFrame()
        vif_data["Feature"] = model.model.exog_names
        
        # Calculate VIF
        vifs = []
        for i in range(X.shape[1]):
            # Skip the intercept during VIF printing to match usual stat software behavior
            if model.model.exog_names[i] == "Intercept":
                vifs.append(np.nan) 
            else:
                try:
                    vifs.append(variance_inflation_factor(X, i))
                except Exception:
                    vifs.append(np.nan)
        
        vif_data["VIF"] = vifs
        print(vif_data.dropna())
        
        # -------- Pretty Equation Generation --------
        eqn = f"√{target} = " if is_sqrt else f"{target} = "
        
        params = model.params
        for name, value in params.items():
            if name == "Intercept":
                eqn += f"{value:+.4e} "
            else:
                # Clean up statsmodels syntax for display
                term_clean = name.replace(":", "·").replace("2", "^2")
                eqn += f"{value:+.4e}·{term_clean} "
                
        print("\n================= RSM EQUATION (Pretty) =================")
        print(eqn)
        
        if is_sqrt:
            print("=========== BACK-TRANSFORMED EQUATION ===========")
            print(f"{target} = ( √{target} )^2")
            
        print("-------------------------------------------------------------\n")

    # ------------------ STEP 3: Graphical Presentation of R-squared ------------------
    print("================ GENERATING R² BAR CHART ================")
    plt.figure(figsize=(8, 6))
    bars = plt.bar(targets, r2_scores, color=['steelblue', 'darkorange', 'forestgreen', 'firebrick'])
    
    plt.title('R² Scores for RSM Models by Target')
    plt.xlabel('Targets')
    plt.ylabel('R² Score')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    # Adjust dynamic scaling for negative R-squared values
    min_r2 = min(r2_scores) if min(r2_scores) < 0 else 0
    max_r2 = max(r2_scores)
    plt.ylim(min_r2 - 0.05, max(1.0, max_r2) + 0.1)
    
    for bar in bars:
        yval = bar.get_height()
        offset = 0.02 if yval >= 0 else -0.05
        va = 'bottom' if yval >= 0 else 'top'
        plt.text(bar.get_x() + bar.get_width() / 2, yval + offset, f'{yval:.4f}', ha='center', va=va, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('RSM_R2_Scores.png', dpi=300)
    print("Saved R-squared chart to 'RSM_R2_Scores.png' ✅")
    plt.show(block=False)  # Show without blocking the prompt

    # ------------------ STEP 3b: Graphical Presentation of NRMSE ------------------
    print("================ GENERATING NRMSE BAR CHART ================")
    plt.figure(figsize=(8, 6))
    bars2 = plt.bar(targets, nrmse_scores, color=['skyblue', 'goldenrod', 'lightgreen', 'indianred'])
    
    plt.title('Normalized RMSE (NRMSE) for RSM Models by Target')
    plt.xlabel('Targets')
    plt.ylabel('NRMSE Score (RMSE / Range)')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    max_nrmse = max(nrmse_scores) if nrmse_scores else 1
    
    for bar in bars2:
        yval = bar.get_height()
        # Position label slightly above the bar max using an absolute offset
        plt.text(bar.get_x() + bar.get_width() / 2, yval + max_nrmse * 0.02, f'{yval:,.4f}', ha='center', va='bottom', fontweight='bold', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('RSM_NRMSE_Scores.png', dpi=300)
    print("Saved NRMSE chart to 'RSM_NRMSE_Scores.png' ✅\n")
    plt.show(block=False)

    # ------------------ STEP 4: Save Results ---------------------
    with open('RSM_HEMS_Multi_results.pkl', 'wb') as f:
        pickle.dump(models_dict, f)
    print("All results saved ✅ (RSM_HEMS_Multi_results.pkl)")

    # ------------------ STEP 4: User-Defined Prediction ------------------
    print("\n================ USER-DEFINED PREDICTION ================")
    try:
        L_u = float(input("Enter L (mm): "))
        W_u = float(input("Enter W (mm): "))
        H_u = float(input("Enter H (mm): "))
        N_u = float(input("Enter N (turns): "))
        I_u = float(input("Enter I (A): "))
        A_u = float(input("Enter A (mm): "))
        
        # Create a DataFrame for the prediction
        x_user = pd.DataFrame({
            'L': [L_u], 'W': [W_u], 'H': [H_u], 'N': [N_u], 'I': [I_u], 'A': [A_u],
            'L2': [L_u**2], 'W2': [W_u**2], 'H2': [H_u**2], 'N2': [N_u**2], 'I2': [I_u**2], 'A2': [A_u**2]
        })
        
        print("\n============= USER INPUTS =============")
        print(x_user)
        
        print("\n============= PREDICTED RESULTS =============")
        for target, is_sqrt in zip(targets, use_sqrt):
            pred_val = models_dict[target].predict(x_user).iloc[0]
            if is_sqrt:
                pred_val = pred_val**2
            print(f"Predicted {target} = {pred_val:.4e}")
            
    except ValueError:
        print("Invalid input for predictions.")
    except EOFError:
        print("Non-interactive terminal detected. Skipping manual input predictions.")
        
    print("\n[ Notice: Closing script. Focus on the chart windows if you wish to review them. ]")
    plt.show()

if __name__ == "__main__":
    main()
