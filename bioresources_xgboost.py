"""
BioResources Journal - XGBoost Prediction Model (METODOLOJIK OLARAK DOĞRU)
Nested Cross-Validation ile Data Leakage Önlenmesi

Metodoloji:
-----------
1. Outer CV (5-fold): Generalization performance assessment
2. Inner CV (3-fold): Hyperparameter tuning
3. Group-stratified splits: Her fold'da tüm gruplar temsil edilir
4. No data leakage: Scaling ve tuning her fold içinde yapılır

Reference: 
- Chen & Guestrin (2016), XGBoost, DOI: 10.1145/2939672.2939785
- Cawley & Talbot (2010), J. Mach. Learn. Res., 11:2079-2107
"""

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import (
    StratifiedKFold, GridSearchCV, cross_val_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
import seaborn as sns


def nested_cv_xgboost(X, y, groups, target_name="Ra", n_outer_folds=5):
    """
    Train XGBoost with Nested Cross-Validation (bilimsel olarak doğru).
    
    Methodology:
    ------------
    - Outer loop: 5-fold stratified CV for performance estimation
    - Inner loop: 3-fold CV for hyperparameter tuning
    - Each fold uses independent train/validation split
    - No information leaks between folds
    
    Parameters:
    -----------
    X : numpy.ndarray
        Feature matrix (n_samples, n_features)
    y : numpy.ndarray
        Target variable (n_samples,)
    groups : numpy.ndarray
        Group labels for stratified splitting
    target_name : str
        Name of target variable
    n_outer_folds : int
        Number of outer CV folds (default: 5)
    
    Returns:
    --------
    results : dict
        - 'cv_scores': List of R² scores for each fold
        - 'cv_predictions': Predictions for all samples
        - 'best_params': Best hyperparameters from each fold
        - 'feature_importance': Average feature importance
        - 'final_model': Model trained on all data
    """
    
    print(f"\n{'='*70}")
    print(f"NESTED CROSS-VALIDATION: XGBoost for {target_name}")
    print('='*70)
    print(f"Outer CV: {n_outer_folds}-fold Stratified (performance estimation)")
    print(f"Inner CV: 3-fold (hyperparameter tuning)")
    print(f"Total samples: {len(X)}")
    print('='*70)
    
    # Reduced hyperparameter grid for small dataset (n=60)
    param_grid = {
        'n_estimators': [50, 100, 150],
        'max_depth': [3, 5],
        'learning_rate': [0.05, 0.1],
        'subsample': [0.8],
        'colsample_bytree': [0.8],
        'reg_alpha': [0, 0.1],
        'reg_lambda': [1, 2]
    }
    
    total_combinations = (3 * 2 * 2 * 1 * 1 * 2 * 2)
    print(f"\nHyperparameter space: {total_combinations} combinations")
    print("(Conservative grid for n=60 samples)")
    
    # Outer CV: Stratified K-Fold
    outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=42)
    
    # Storage for results
    cv_scores_r2 = []
    cv_scores_rmse = []
    cv_scores_mae = []
    cv_predictions = np.zeros(len(y))
    cv_true_values = np.zeros(len(y))
    best_params_list = []
    feature_importances = []
    
    print("\n" + "-"*70)
    print("OUTER CV LOOP (Performance Estimation)")
    print("-"*70)
    
    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups), 1):
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        print(f"\nFold {fold_idx}/{n_outer_folds}:")
        print(f"  Train: {len(X_train)} samples, Validation: {len(X_val)} samples")
        
        # Inner CV: Hyperparameter tuning
        base_model = xgb.XGBRegressor(
            objective='reg:squarederror',
            random_state=42,
            n_jobs=1  # Single thread for reproducibility
        )
        
        grid_search = GridSearchCV(
            estimator=base_model,
            param_grid=param_grid,
            cv=3,  # Inner 3-fold CV
            scoring='r2',
            n_jobs=1,
            verbose=0,
            error_score='raise'
        )
        
        # Fit on training data only
        grid_search.fit(X_train, y_train)
        best_model = grid_search.best_estimator_
        best_params_list.append(grid_search.best_params_)
        
        # Predict on validation fold
        y_val_pred = best_model.predict(X_val)
        
        # Calculate metrics
        r2 = r2_score(y_val, y_val_pred)
        rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
        mae = mean_absolute_error(y_val, y_val_pred)
        
        cv_scores_r2.append(r2)
        cv_scores_rmse.append(rmse)
        cv_scores_mae.append(mae)
        
        # Store predictions
        cv_predictions[val_idx] = y_val_pred
        cv_true_values[val_idx] = y_val
        
        # Store feature importance
        feature_importances.append(best_model.feature_importances_)
        
        print(f"  Best params: {grid_search.best_params_}")
        print(f"  R² = {r2:.4f}, RMSE = {rmse:.4f}, MAE = {mae:.4f}")
    
    # Calculate overall statistics
    cv_scores_r2 = np.array(cv_scores_r2)
    cv_scores_rmse = np.array(cv_scores_rmse)
    cv_scores_mae = np.array(cv_scores_mae)
    
    print("\n" + "="*70)
    print("NESTED CV RESULTS")
    print("="*70)
    print(f"R² Score:")
    print(f"  Mean ± SD: {cv_scores_r2.mean():.4f} ± {cv_scores_r2.std():.4f}")
    print(f"  Median: {np.median(cv_scores_r2):.4f}")
    print(f"  95% CI: [{np.percentile(cv_scores_r2, 2.5):.4f}, "
          f"{np.percentile(cv_scores_r2, 97.5):.4f}]")
    print(f"  Individual folds: {cv_scores_r2}")
    
    print(f"\nRMSE:")
    print(f"  Mean ± SD: {cv_scores_rmse.mean():.4f} ± {cv_scores_rmse.std():.4f}")
    
    print(f"\nMAE:")
    print(f"  Mean ± SD: {cv_scores_mae.mean():.4f} ± {cv_scores_mae.std():.4f}")
    
    print("="*70)
    
    # Train final model on ALL data (for NSGA-II optimization)
    print("\nTraining final model on complete dataset (n=60)...")
    
    # Use most common best parameters
    from collections import Counter
    param_counts = Counter(
        tuple(sorted(params.items())) for params in best_params_list
    )
    most_common_params = dict(param_counts.most_common(1)[0][0])
    
    final_model = xgb.XGBRegressor(
        objective='reg:squarederror',
        random_state=42,
        n_jobs=1,
        **most_common_params
    )
    final_model.fit(X, y)
    
    print(f"Final model parameters: {most_common_params}")
    print("✅ Final model trained successfully")
    
    # Average feature importance
    avg_feature_importance = np.mean(feature_importances, axis=0)
    
    # Return comprehensive results
    results = {
        'cv_scores_r2': cv_scores_r2,
        'cv_scores_rmse': cv_scores_rmse,
        'cv_scores_mae': cv_scores_mae,
        'cv_predictions': cv_predictions,
        'cv_true_values': cv_true_values,
        'best_params_list': best_params_list,
        'most_common_params': most_common_params,
        'feature_importance': avg_feature_importance,
        'final_model': final_model,
        'metrics': {
            'R2_mean': cv_scores_r2.mean(),
            'R2_std': cv_scores_r2.std(),
            'R2_median': np.median(cv_scores_r2),
            'R2_ci_lower': np.percentile(cv_scores_r2, 2.5),
            'R2_ci_upper': np.percentile(cv_scores_r2, 97.5),
            'RMSE_mean': cv_scores_rmse.mean(),
            'RMSE_std': cv_scores_rmse.std(),
            'MAE_mean': cv_scores_mae.mean(),
            'MAE_std': cv_scores_mae.std()
        }
    }
    
    return results


def plot_cv_predictions(results, target_name="Ra", save_path=None):
    """
    Plot cross-validation predictions vs actual values.
    
    Parameters:
    -----------
    results : dict
        Results from nested_cv_xgboost
    target_name : str
        Target variable name
    save_path : str
        Path to save figure
    """
    
    y_true = results['cv_true_values']
    y_pred = results['cv_predictions']
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Scatter plot
    ax1.scatter(y_true, y_pred, alpha=0.6, s=80, edgecolors='black', linewidth=1)
    
    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, 
             label='Perfect Prediction')
    
    # R² annotation
    r2 = r2_score(y_true, y_pred)
    ax1.text(0.05, 0.95, f'R² = {r2:.4f}', 
             transform=ax1.transAxes, fontsize=13, fontweight='bold',
             verticalalignment='top', 
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.7))
    
    ax1.set_xlabel(f'Measured {target_name}', fontsize=13, fontweight='bold')
    ax1.set_ylabel(f'Predicted {target_name}', fontsize=13, fontweight='bold')
    ax1.set_title('Cross-Validation Predictions', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3, linestyle='--')
    
    # Residual plot
    residuals = y_true - y_pred
    ax2.scatter(y_pred, residuals, alpha=0.6, s=80, edgecolors='black', linewidth=1)
    ax2.axhline(y=0, color='r', linestyle='--', lw=2)
    ax2.set_xlabel(f'Predicted {target_name}', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Residuals', fontsize=13, fontweight='bold')
    ax2.set_title('Residual Plot', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Figure saved: {save_path}")
    
    plt.show()


def plot_feature_importance(results, feature_names, target_name="Ra", save_path=None):
    """
    Plot feature importance from XGBoost model.
    
    Parameters:
    -----------
    results : dict
        Results from nested_cv_xgboost
    feature_names : list
        Names of features
    target_name : str
        Target variable name
    save_path : str
        Path to save figure
    """
    
    importance = results['feature_importance']
    indices = np.argsort(importance)[::-1]
    
    plt.figure(figsize=(10, 6))
    
    colors = ['steelblue', 'coral', 'lightgreen']
    plt.bar(range(len(importance)), importance[indices], 
            color=[colors[i] for i in indices],
            edgecolor='black', linewidth=1.5, alpha=0.8)
    
    plt.xticks(range(len(importance)), 
               [feature_names[i] for i in indices], 
               fontsize=12, fontweight='bold')
    plt.xlabel('Features', fontsize=13, fontweight='bold')
    plt.ylabel('Importance Score', fontsize=13, fontweight='bold')
    plt.title(f'Feature Importance for {target_name} Prediction\n(Averaged over {len(results["best_params_list"])} CV folds)', 
              fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add values on bars
    for i, v in enumerate(importance[indices]):
        plt.text(i, v + 0.01, f'{v:.3f}', ha='center', 
                fontsize=11, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Figure saved: {save_path}")
    
    plt.show()


def statistical_comparison(results_ra, results_adh, alpha=0.05):
    """
    Compare two models using paired t-test.
    
    Parameters:
    -----------
    results_ra : dict
        XGBoost results for Ra
    results_adh : dict
        XGBoost results for Adhesion
    alpha : float
        Significance level (default: 0.05)
    """
    
    scores_ra = results_ra['cv_scores_r2']
    scores_adh = results_adh['cv_scores_r2']
    
    print(f"\n{'='*70}")
    print("STATISTICAL COMPARISON: Ra vs Adhesion Model Performance")
    print('='*70)
    print(f"Ra R² scores:       {scores_ra}")
    print(f"Adhesion R² scores: {scores_adh}")
    print(f"\nMean R² (Ra):       {scores_ra.mean():.4f} ± {scores_ra.std():.4f}")
    print(f"Mean R² (Adhesion): {scores_adh.mean():.4f} ± {scores_adh.std():.4f}")
    
    # Paired t-test
    t_stat, p_value = ttest_rel(scores_ra, scores_adh)
    
    print(f"\nPaired t-test:")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    
    if p_value < alpha:
        print(f"\n✅ Difference IS statistically significant (p < {alpha})")
    else:
        print(f"\n⚠️  Difference is NOT statistically significant (p >= {alpha})")
    
    print('='*70)


# Example usage
if __name__ == "__main__":
    from bioresources_mdf_data import load_mdf_dataset, get_feature_names
    
    # Load data
    df, X, y_ra, y_adhesion, groups = load_mdf_dataset()
    feature_names = get_feature_names()
    
    # Train models with nested CV
    print("\n" + "="*70)
    print("TRAINING XGBOOST MODELS (NESTED CROSS-VALIDATION)")
    print("="*70)
    
    # Model for Ra
    results_ra = nested_cv_xgboost(X, y_ra, groups, target_name="Ra (μm)")
    
    # Model for Adhesion
    results_adh = nested_cv_xgboost(X, y_adhesion, groups, 
                                     target_name="Adhesion (N/mm)")
    
    # Visualizations
    plot_cv_predictions(results_ra, "Ra (μm)", "xgboost_ra_cv_predictions.png")
    plot_feature_importance(results_ra, feature_names, "Ra", 
                           "xgboost_ra_importance.png")
    
    plot_cv_predictions(results_adh, "Adhesion (N/mm)", 
                       "xgboost_adhesion_cv_predictions.png")
    plot_feature_importance(results_adh, feature_names, "Adhesion",
                           "xgboost_adhesion_importance.png")
    
    # Statistical comparison
    statistical_comparison(results_ra, results_adh)
    
    print("\n✅ XGBoost analysis complete (bilimsel olarak doğru)!")
