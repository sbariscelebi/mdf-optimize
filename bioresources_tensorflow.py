"""
BioResources Journal - TensorFlow ANN Model (METODOLOJIK OLARAK DOĞRU)
Nested Cross-Validation ile XGBoost Karşılaştırması

Metodoloji:
-----------
1. Nested CV (5-fold outer, no inner tuning - fixed architecture)
2. Simplified architecture for small dataset (n=60)
3. Feature scaling INSIDE CV loops (no data leakage)
4. Early stopping to prevent overfitting
5. Statistical comparison with XGBoost

Reference: Sofuoglu (2015), BioResources 10(4):6797-6808
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from scipy.stats import ttest_rel
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Suppress TensorFlow warnings
tf.get_logger().setLevel('ERROR')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Set random seeds
np.random.seed(42)
tf.random.set_seed(42)


def build_ann_model(input_dim=3, architecture='simple'):
    """
    Build ANN model suitable for small datasets.
    
    Architecture philosophy for n=60:
    - Simple structure: 2 hidden layers
    - Small layer sizes: 16 and 8 neurons (not 64-32-16)
    - Aggressive dropout: 0.3 (not 0.2)
    - L2 regularization: Prevent overfitting
    - NO BatchNormalization: Unstable with small batches
    
    Parameters:
    -----------
    input_dim : int
        Number of input features (default: 3)
    architecture : str
        Model architecture ('simple' or 'minimal')
    
    Returns:
    --------
    model : keras.Sequential
        Compiled ANN model
    """
    
    if architecture == 'simple':
        # Recommended for n=60
        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(16, activation='relu', 
                        kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.Dropout(0.3),
            layers.Dense(8, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.Dropout(0.3),
            layers.Dense(1, activation='linear')
        ])
    elif architecture == 'minimal':
        # Even more conservative
        model = keras.Sequential([
            layers.Input(shape=(input_dim,)),
            layers.Dense(8, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.01)),
            layers.Dropout(0.4),
            layers.Dense(1, activation='linear')
        ])
    else:
        raise ValueError("Architecture must be 'simple' or 'minimal'")
    
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.01),
        loss='mse',
        metrics=['mae']
    )
    
    return model


def nested_cv_ann(X, y, groups, target_name="Ra", n_outer_folds=5, 
                  architecture='simple'):
    """
    Train ANN with Nested Cross-Validation.
    
    Note: No inner CV for hyperparameter tuning (architecture is fixed)
    Rationale: With n=60, further splitting would be unreliable
    
    Parameters:
    -----------
    X : numpy.ndarray
        Feature matrix (will be scaled inside CV)
    y : numpy.ndarray
        Target variable
    groups : numpy.ndarray
        Group labels for stratified splitting
    target_name : str
        Target variable name
    n_outer_folds : int
        Number of CV folds (default: 5)
    architecture : str
        Model architecture ('simple' or 'minimal')
    
    Returns:
    --------
    results : dict
        CV results and final model
    """
    
    print(f"\n{'='*70}")
    print(f"NESTED CROSS-VALIDATION: TensorFlow ANN for {target_name}")
    print('='*70)
    print(f"Architecture: {architecture} (fixed, no hyperparameter tuning)")
    print(f"Outer CV: {n_outer_folds}-fold Stratified")
    print(f"Rationale: With n=60, inner CV would be unreliable")
    print('='*70)
    
    # Outer CV
    outer_cv = StratifiedKFold(n_splits=n_outer_folds, shuffle=True, random_state=42)
    
    # Storage
    cv_scores_r2 = []
    cv_scores_rmse = []
    cv_scores_mae = []
    cv_predictions = np.zeros(len(y))
    cv_true_values = np.zeros(len(y))
    training_histories = []
    
    print("\n" + "-"*70)
    print("OUTER CV LOOP (Performance Estimation)")
    print("-"*70)
    
    for fold_idx, (train_idx, val_idx) in enumerate(outer_cv.split(X, groups), 1):
        # Split data
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        print(f"\nFold {fold_idx}/{n_outer_folds}:")
        print(f"  Train: {len(X_train)} samples, Validation: {len(X_val)} samples")
        
        # Scale features INSIDE CV fold (prevent data leakage)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        # Build model
        model = build_ann_model(input_dim=X.shape[1], architecture=architecture)
        
        # Early stopping callback
        early_stop = callbacks.EarlyStopping(
            monitor='loss',
            patience=50,
            restore_best_weights=True,
            verbose=0
        )
        
        # Train model
        history = model.fit(
            X_train_scaled, y_train,
            epochs=300,
            batch_size=8,
            callbacks=[early_stop],
            verbose=0
        )
        
        training_histories.append(history)
        
        # Predict on validation fold
        y_val_pred = model.predict(X_val_scaled, verbose=0).flatten()
        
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
        
        epochs_trained = len(history.history['loss'])
        print(f"  Epochs trained: {epochs_trained}/300")
        print(f"  R² = {r2:.4f}, RMSE = {rmse:.4f}, MAE = {mae:.4f}")
    
    # Calculate statistics
    cv_scores_r2 = np.array(cv_scores_r2)
    cv_scores_rmse = np.array(cv_scores_rmse)
    cv_scores_mae = np.array(cv_scores_mae)
    
    print("\n" + "="*70)
    print("NESTED CV RESULTS (TensorFlow ANN)")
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
    
    # Train final model on ALL data
    print("\nTraining final model on complete dataset (n=60)...")
    
    scaler_final = StandardScaler()
    X_scaled_all = scaler_final.fit_transform(X)
    
    final_model = build_ann_model(input_dim=X.shape[1], architecture=architecture)
    
    early_stop = callbacks.EarlyStopping(
        monitor='loss',
        patience=50,
        restore_best_weights=True,
        verbose=0
    )
    
    history_final = final_model.fit(
        X_scaled_all, y,
        epochs=300,
        batch_size=8,
        callbacks=[early_stop],
        verbose=0
    )
    
    print(f"Final model trained for {len(history_final.history['loss'])} epochs")
    print("✅ Final model trained successfully")
    
    # Return results
    results = {
        'cv_scores_r2': cv_scores_r2,
        'cv_scores_rmse': cv_scores_rmse,
        'cv_scores_mae': cv_scores_mae,
        'cv_predictions': cv_predictions,
        'cv_true_values': cv_true_values,
        'training_histories': training_histories,
        'final_model': final_model,
        'final_scaler': scaler_final,
        'final_history': history_final,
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


def compare_xgboost_vs_ann(xgb_results, ann_results, alpha=0.05):
    """
    Statistically compare XGBoost vs ANN using paired t-test.
    
    Parameters:
    -----------
    xgb_results : dict
        XGBoost CV results
    ann_results : dict
        ANN CV results
    alpha : float
        Significance level
    """
    
    xgb_scores = xgb_results['cv_scores_r2']
    ann_scores = ann_results['cv_scores_r2']
    
    print(f"\n{'='*70}")
    print("STATISTICAL COMPARISON: XGBoost vs TensorFlow ANN")
    print('='*70)
    
    print(f"\nXGBoost R² scores: {xgb_scores}")
    print(f"ANN R² scores:     {ann_scores}")
    
    print(f"\nXGBoost: {xgb_scores.mean():.4f} ± {xgb_scores.std():.4f}")
    print(f"ANN:     {ann_scores.mean():.4f} ± {ann_scores.std():.4f}")
    print(f"Difference: {(xgb_scores.mean() - ann_scores.mean()):.4f}")
    
    # Paired t-test
    t_stat, p_value = ttest_rel(xgb_scores, ann_scores)
    
    print(f"\nPaired t-test:")
    print(f"  Null hypothesis: XGBoost and ANN have same performance")
    print(f"  t-statistic: {t_stat:.4f}")
    print(f"  p-value: {p_value:.4f}")
    
    if p_value < alpha:
        print(f"\n✅ Difference IS statistically significant (p < {alpha})")
        if xgb_scores.mean() > ann_scores.mean():
            improvement = ((xgb_scores.mean() - ann_scores.mean()) / 
                          ann_scores.mean() * 100)
            print(f"   → XGBoost outperforms ANN by {improvement:.2f}%")
            print(f"   → Conclusion: XGBoost is significantly better")
        else:
            improvement = ((ann_scores.mean() - xgb_scores.mean()) / 
                          xgb_scores.mean() * 100)
            print(f"   → ANN outperforms XGBoost by {improvement:.2f}%")
            print(f"   → Conclusion: ANN is significantly better")
    else:
        print(f"\n⚠️  Difference is NOT statistically significant (p >= {alpha})")
        print(f"   → Both models perform similarly")
        print(f"   → Cannot claim one is better than the other")
    
    print('='*70)


def plot_training_history(results, target_name="Ra", save_path=None):
    """
    Plot average training history across CV folds.
    
    Parameters:
    -----------
    results : dict
        ANN CV results
    target_name : str
        Target variable name
    save_path : str
        Path to save figure
    """
    
    histories = results['training_histories']
    
    # Get average loss across folds
    max_epochs = max(len(h.history['loss']) for h in histories)
    avg_loss = np.zeros(max_epochs)
    avg_mae = np.zeros(max_epochs)
    counts = np.zeros(max_epochs)
    
    for history in histories:
        epochs = len(history.history['loss'])
        avg_loss[:epochs] += history.history['loss']
        avg_mae[:epochs] += history.history['mae']
        counts[:epochs] += 1
    
    avg_loss = avg_loss / counts
    avg_mae = avg_mae / counts
    
    # Plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Loss
    ax1.plot(avg_loss, linewidth=2, label='Average Training Loss')
    ax1.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Mean Squared Error', fontsize=13, fontweight='bold')
    ax1.set_title(f'Training History - {target_name}\n(Averaged over {len(histories)} folds)', 
                 fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(alpha=0.3, linestyle='--')
    
    # MAE
    ax2.plot(avg_mae, linewidth=2, color='coral', label='Average MAE')
    ax2.set_xlabel('Epoch', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Mean Absolute Error', fontsize=13, fontweight='bold')
    ax2.set_title(f'MAE History - {target_name}\n(Averaged over {len(histories)} folds)', 
                 fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Figure saved: {save_path}")
    
    plt.show()


# Example usage
if __name__ == "__main__":
    from bioresources_mdf_data import load_mdf_dataset
    
    # Load data
    df, X, y_ra, y_adhesion, groups = load_mdf_dataset()
    
    # Train ANN models with nested CV
    print("\n" + "="*70)
    print("TRAINING TENSORFLOW ANN MODELS (NESTED CROSS-VALIDATION)")
    print("="*70)
    
    # Model for Ra
    results_ann_ra = nested_cv_ann(X, y_ra, groups, 
                                    target_name="Ra (μm)", 
                                    architecture='simple')
    
    # Model for Adhesion
    results_ann_adh = nested_cv_ann(X, y_adhesion, groups, 
                                     target_name="Adhesion (N/mm)",
                                     architecture='simple')
    
    # Plot training history
    plot_training_history(results_ann_ra, "Ra (μm)", 
                         "ann_ra_training_history.png")
    plot_training_history(results_ann_adh, "Adhesion (N/mm)", 
                         "ann_adh_training_history.png")
    
    print("\n✅ TensorFlow ANN analysis complete (bilimsel olarak doğru)!")
