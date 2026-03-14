% =============================================================
% HEMS RSM ANALYSIS (6 Parameters, Full Quadratic Model)
% MULTIPLE TARGETS: f(kn) mesh 10, J, B, Ohm loss
% =============================================================
clc; clear; close all;

%% ------------------ STEP 1: Load Data (Preserve Column Names) ------------------
data = readtable('RSM(HEMSmark1).csv', 'VariableNamingRule', 'preserve');
disp('Original Column Names in File:');
disp(data.Properties.VariableNames)

% Rename response columns to standard MATLAB identifiers
% According to the CSV headers: L, W, H, N, I, A, f(kn) mesh 10, J, B, Ohm loss,,
data.Properties.VariableNames{7} = 'Lift';
data.Properties.VariableNames{8} = 'J';
data.Properties.VariableNames{9} = 'B';
data.Properties.VariableNames{10} = 'OhmLoss';

% Ensure predictor names are exactly correct (case sensitive)
expectedVars = {'L','W','H','N','I','A','Lift','J','B','OhmLoss'};
if size(data, 2) > 10
    % Keep only the first 10 columns to ignore trailing commas/empty columns
    data = data(:, 1:10);
end
data.Properties.VariableNames = expectedVars;
T = data;
disp('Data Loaded and Column Names Fixed ✅');
disp(T(1:5,:)) % show first rows to verify

%% ------------------ STEP 2: Loop Through Each Target to Perform RSM -----------------
% The 4 targets we want to analyze:
targets = {'Lift', 'J', 'B', 'OhmLoss'};
models = struct(); % Store trained models

% Define whether to use Square Root Transformation for each target.
% Kept true for Lift based on original code, false for others.
use_sqrt = [true, false, false, false]; 

for t_idx = 1:length(targets)
    target = targets{t_idx};
    is_sqrt = use_sqrt(t_idx);
    
    fprintf('\n=============================================================\n');
    fprintf('                 ANALYZING RESPONSE: %s\n', target);
    fprintf('=============================================================\n');
    
    % Fetch target variable
    target_data = T.(target);
    actual_target_name = target;
    
    if is_sqrt
        disp(['Applying Square Root Transformation for ', target]);
        T.([target '_sqrt']) = sqrt(target_data);
        actual_target_name = [target '_sqrt'];
    end
    
    % Formula for Full Quadratic RSM
    formula = [actual_target_name, ' ~ L + W + H + N + I + A + ' ...
               'L:W + L:H + L:N + L:I + L:A + ' ...
               'W:H + W:N + W:I + W:A + ' ...
               'H:N + H:I + H:A + ' ...
               'N:I + N:A + I:A + ' ...
               'L^2 + W^2 + H^2 + N^2 + I^2 + A^2'];
           
    lm = fitlm(T, formula);
    models.(target) = lm; % store the trained model 
    
    disp('RSM Model Fitted ✅');
    disp('================ MODEL SUMMARY ================');
    disp(lm);
    
    anovaTbl = anova(lm);
    disp('================ ANOVA TABLE =================');
    disp(anovaTbl);
    
    %% -------- R² Stats --------
    R2 = lm.Rsquared.Ordinary;
    R2adj = lm.Rsquared.Adjusted;
    RMSE = lm.RMSE;
    fprintf('R² = %.4f\n', R2);
    fprintf('Adj R² = %.4f\n', R2adj);
    fprintf('RMSE = %.4f\n', RMSE);
    
    %% -------- PRESS & Predicted R² --------
    h = lm.Diagnostics.HatMatrix;
    residuals = lm.Residuals.Raw;
    PRESS = sum((residuals ./ (1 - diag(h))).^2);
    
    TSS = sum((T.(actual_target_name) - mean(T.(actual_target_name))).^2);
    R2pred = 1 - (PRESS / TSS);
    
    fprintf('PRESS = %.4f\n', PRESS);
    fprintf('Predicted R² = %.4f\n', R2pred);
    
    %% -------- VIF --------
    % Check for Multicollinearity
    X = lm.Variables{:,1:end-1};
    [numObs, numPred] = size(X);
    VIF = zeros(1, numPred);
    for i = 1:numPred
        Xi = X(:,i);
        Xtemp = X;
        Xtemp(:,i) = [];
        lm_i = fitlm(Xtemp, Xi);
        VIF(i) = 1 / (1 - lm_i.Rsquared.Ordinary);
    end
    VIFtable = array2table(VIF, 'VariableNames', lm.PredictorNames);
    disp('=========== VIF TABLE ===========');
    disp(VIFtable);
    
    %% -------- Pretty Equation Generation --------
    coeffs = lm.Coefficients;
    terms = coeffs.Properties.RowNames;
    beta = coeffs.Estimate;
    
    if is_sqrt
        eqn = "√" + target + " = ";
    else
        eqn = target + " = ";
    end
    
    for i = 1:length(beta)
        term = terms{i};
        if strcmp(term,'(Intercept)')
            eqn = eqn + sprintf('%+.4e ', beta(i)); % using scientific notation for precise intercepts
        else
            term_clean = strrep(term,':','·');
            term_clean = strrep(term,'^','^');
            eqn = eqn + sprintf('%+.4e·%s ', beta(i), term_clean);
        end
    end
    disp('================= RSM EQUATION (Pretty) =================');
    disp(eqn);
    
    if is_sqrt
        disp('=========== BACK-TRANSFORMED EQUATION ===========');
        disp([target, ' = ( √', target, ' )^2']);
    end
    
    fprintf('-------------------------------------------------------------\n');
end

%% ------------------ STEP 3: Save Results ---------------------
save('RSM_HEMS_Multi_results.mat', 'models');
disp('All results saved ✅ (RSM_HEMS_Multi_results.mat)');

%% ------------------ STEP 4: User-Defined Prediction ------------------
fprintf('\n================ USER-DEFINED PREDICTION ================\n');
L_u = input('Enter L (mm): ');
W_u = input('Enter W (mm): ');
H_u = input('Enter H (mm): ');
N_u = input('Enter N (turns): ');
I_u = input('Enter I (A): ');
A_u = input('Enter A (mm): ');

X_user = table(L_u, W_u, H_u, N_u, I_u, A_u, ...
              'VariableNames', {'L','W','H','N','I','A'});
disp('============= USER INPUTS =============');
disp(X_user);

fprintf('\n============= PREDICTED RESULTS =============\n');
for t_idx = 1:length(targets)
    target = targets{t_idx};
    is_sqrt = use_sqrt(t_idx);
    
    pred_val = predict(models.(target), X_user);
    if is_sqrt
        pred_val = pred_val^2; % back-transform if it was sqrt
    end
    
    fprintf('Predicted %s = %.4e\n', target, pred_val);
end
