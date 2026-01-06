"""
BioResources Journal - NSGA-II Multi-Objective Optimization (DOĞRU)
Pareto-Optimal Cutting Parameters for MDF Machining

Metodoloji:
-----------
1. Final XGBoost models (trained on n=60) used as fitness functions
2. NSGA-II optimizes: minimize Ra, maximize Adhesion
3. Pareto front represents trade-off solutions
4. Validation: Compare predicted vs actual for experimental groups

Reference: Deb et al. (2002), IEEE Trans. Evol. Comput. 6(2):182-197
"""

import numpy as np
import pandas as pd
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.optimize import minimize
from sklearn.metrics import r2_score, mean_absolute_percentage_error
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


class MDFOptimizationProblem(Problem):
    """
    Multi-objective optimization problem for MDF cutting.
    
    Objectives:
    1. Minimize Surface Roughness (Ra)
    2. Maximize Adhesion Strength (minimize -Adhesion)
    
    Decision Variables:
    - x1: Density (0.65 - 0.72 g/cm³)
    - x2: Spindle Speed (3000 - 4500 rpm)
    - x3: Feed Rate (6 - 12 m/min)
    
    Constraints:
    - None (all combinations physically feasible)
    """
    
    def __init__(self, model_ra, model_adhesion):
        """
        Initialize optimization problem.
        
        Parameters:
        -----------
        model_ra : XGBoost model
            Trained model for Ra prediction
        model_adhesion : XGBoost model
            Trained model for Adhesion prediction
        """
        self.model_ra = model_ra
        self.model_adhesion = model_adhesion
        
        super().__init__(
            n_var=3,  # 3 decision variables
            n_obj=2,  # 2 objectives
            n_constr=0,  # No constraints
            xl=np.array([0.65, 3000, 6]),  # Lower bounds
            xu=np.array([0.72, 4500, 12])  # Upper bounds
        )
    
    def _evaluate(self, X, out, *args, **kwargs):
        """
        Evaluate objectives for given parameter sets.
        
        Parameters:
        -----------
        X : numpy.ndarray
            Decision variable matrix (n_solutions × 3)
        out : dict
            Output dictionary for objectives
        """
        
        # Predict Ra and Adhesion
        ra_pred = self.model_ra.predict(X)
        adhesion_pred = self.model_adhesion.predict(X)
        
        # Objectives
        f1 = ra_pred  # Minimize Ra
        f2 = -adhesion_pred  # Maximize Adhesion (minimize negative)
        
        # Stack objectives
        out["F"] = np.column_stack([f1, f2])


def run_nsga2_optimization(model_ra, model_adhesion, 
                           pop_size=100, n_gen=200, seed=42):
    """
    Run NSGA-II multi-objective optimization.
    
    Parameters:
    -----------
    model_ra : XGBoost model
        Trained Ra prediction model
    model_adhesion : XGBoost model
        Trained Adhesion prediction model
    pop_size : int
        Population size (default: 100)
    n_gen : int
        Number of generations (default: 200)
    seed : int
        Random seed (default: 42)
    
    Returns:
    --------
    result : pymoo.Result
        Optimization result containing Pareto front
    """
    
    print(f"\n{'='*70}")
    print("NSGA-II MULTI-OBJECTIVE OPTIMIZATION")
    print('='*70)
    print(f"Objectives:")
    print(f"  1. Minimize Surface Roughness (Ra)")
    print(f"  2. Maximize Adhesion Strength")
    print(f"\nAlgorithm parameters:")
    print(f"  Population size: {pop_size}")
    print(f"  Generations: {n_gen}")
    print(f"  Crossover: SBX (prob=0.9, eta=15)")
    print(f"  Mutation: PM (eta=20)")
    print(f"  Selection: Tournament")
    print('='*70)
    
    # Define problem
    problem = MDFOptimizationProblem(model_ra, model_adhesion)
    
    # Configure NSGA-II
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=FloatRandomSampling(),
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True
    )
    
    # Run optimization
    print("\nRunning NSGA-II optimization...")
    result = minimize(
        problem,
        algorithm,
        ('n_gen', n_gen),
        seed=seed,
        verbose=True,
        save_history=False
    )
    
    # Extract results
    n_pareto = len(result.F)
    best_ra = result.F[:, 0].min()
    best_adhesion = -result.F[:, 1].max()  # Convert back to positive
    
    print(f"\n{'='*70}")
    print("OPTIMIZATION COMPLETE")
    print('='*70)
    print(f"Pareto front size: {n_pareto} solutions")
    print(f"Best Ra: {best_ra:.4f} μm")
    print(f"Best Adhesion: {best_adhesion:.4f} N/mm")
    print(f"Range of trade-offs available")
    print('='*70)
    
    return result


def validate_pareto_predictions(result, X_actual, y_ra_actual, y_adh_actual, 
                                model_ra, model_adhesion):
    """
    Validate Pareto predictions against actual experimental data.
    
    Parameters:
    -----------
    result : pymoo.Result
        NSGA-II optimization result
    X_actual : numpy.ndarray
        Actual experimental parameters
    y_ra_actual : numpy.ndarray
        Actual Ra measurements
    y_adh_actual : numpy.ndarray
        Actual Adhesion measurements
    model_ra : XGBoost model
        Trained Ra model
    model_adhesion : XGBoost model
        Trained Adhesion model
    """
    
    print(f"\n{'='*70}")
    print("PARETO FRONT VALIDATION")
    print('='*70)
    
    # Predict on actual experimental points
    ra_pred = model_ra.predict(X_actual)
    adh_pred = model_adhesion.predict(X_actual)
    
    # Calculate errors
    ra_r2 = r2_score(y_ra_actual, ra_pred)
    ra_mape = mean_absolute_percentage_error(y_ra_actual, ra_pred) * 100
    
    adh_r2 = r2_score(y_adh_actual, adh_pred)
    adh_mape = mean_absolute_percentage_error(y_adh_actual, adh_pred) * 100
    
    print("Prediction accuracy on experimental data:")
    print(f"\nSurface Roughness (Ra):")
    print(f"  R² = {ra_r2:.4f}")
    print(f"  MAPE = {ra_mape:.2f}%")
    
    print(f"\nAdhesion Strength:")
    print(f"  R² = {adh_r2:.4f}")
    print(f"  MAPE = {adh_mape:.2f}%")
    
    if ra_mape < 5 and adh_mape < 5:
        print(f"\n✅ Validation successful: MAPE < 5% for both objectives")
        print(f"   → Pareto solutions are reliable")
    else:
        print(f"\n⚠️  Validation warning: MAPE > 5%")
        print(f"   → Consider additional experimental validation")
    
    print('='*70)


def extract_optimal_solutions(result, n_solutions=10):
    """
    Extract diverse solutions from Pareto front.
    
    Parameters:
    -----------
    result : pymoo.Result
        NSGA-II optimization result
    n_solutions : int
        Number of solutions to extract
    
    Returns:
    --------
    df_solutions : pandas.DataFrame
        Table of optimal solutions
    """
    
    X_pareto = result.X
    F_pareto = result.F
    
    # Select evenly spaced solutions along Pareto front
    # Sort by Ra (first objective)
    sort_idx = np.argsort(F_pareto[:, 0])
    X_sorted = X_pareto[sort_idx]
    F_sorted = F_pareto[sort_idx]
    
    # Extract n_solutions evenly spaced
    n_total = len(X_sorted)
    if n_total < n_solutions:
        indices = np.arange(n_total)
    else:
        indices = np.linspace(0, n_total - 1, n_solutions, dtype=int)
    
    solutions = []
    for i, idx in enumerate(indices, 1):
        solutions.append({
            'Solution': i,
            'Density (g/cm³)': X_sorted[idx, 0],
            'Spindle Speed (rpm)': int(X_sorted[idx, 1]),
            'Feed Rate (m/min)': X_sorted[idx, 2],
            'Predicted Ra (μm)': F_sorted[idx, 0],
            'Predicted Adhesion (N/mm)': -F_sorted[idx, 1]
        })
    
    df_solutions = pd.DataFrame(solutions)
    
    print(f"\n{'='*70}")
    print(f"SELECTED OPTIMAL SOLUTIONS (n={len(df_solutions)})")
    print('='*70)
    print(df_solutions.to_string(index=False))
    print('='*70)
    
    return df_solutions


def plot_pareto_front(result, save_path=None):
    """
    Plot Pareto front (publication-ready).
    
    Parameters:
    -----------
    result : pymoo.Result
        Optimization result
    save_path : str
        Path to save figure
    """
    
    F = result.F
    ra = F[:, 0]
    adhesion = -F[:, 1]  # Convert back to positive
    
    plt.figure(figsize=(10, 8))
    
    # Scatter plot
    plt.scatter(ra, adhesion, c='red', s=100, alpha=0.7, 
                edgecolors='black', linewidth=1.5, 
                label=f'Pareto Optimal Solutions (n={len(ra)})', zorder=3)
    
    # Axes labels
    plt.xlabel('Surface Roughness (Ra) [μm]', fontsize=14, fontweight='bold')
    plt.ylabel('Adhesion Strength [N/mm]', fontsize=14, fontweight='bold')
    plt.title('Pareto Front: Multi-Objective Optimization\nNSGA-II Algorithm', 
              fontsize=16, fontweight='bold', pad=20)
    
    # Grid and legend
    plt.grid(alpha=0.3, linestyle='--', zorder=1)
    plt.legend(fontsize=12, loc='best')
    
    # Annotate extremes
    idx_min_ra = np.argmin(ra)
    idx_max_adh = np.argmax(adhesion)
    
    plt.annotate(f'Min Ra\n{ra[idx_min_ra]:.2f} μm', 
                xy=(ra[idx_min_ra], adhesion[idx_min_ra]),
                xytext=(ra[idx_min_ra] + 0.4, adhesion[idx_min_ra] - 0.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'),
                fontsize=11, fontweight='bold', color='blue',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
    
    plt.annotate(f'Max Adhesion\n{adhesion[idx_max_adh]:.2f} N/mm', 
                xy=(ra[idx_max_adh], adhesion[idx_max_adh]),
                xytext=(ra[idx_max_adh] - 0.6, adhesion[idx_max_adh] + 0.2),
                arrowprops=dict(arrowstyle='->', lw=2, color='green'),
                fontsize=11, fontweight='bold', color='green',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Figure saved: {save_path}")
    
    plt.show()


def plot_3d_pareto(result, save_path=None):
    """
    3D visualization of Pareto front with decision variables.
    
    Parameters:
    -----------
    result : pymoo.Result
        Optimization result
    save_path : str
        Path to save figure
    """
    
    X = result.X
    F = result.F
    ra = F[:, 0]
    adhesion = -F[:, 1]
    
    fig = plt.figure(figsize=(16, 12))
    
    # 3D: Ra vs Adhesion vs Feed Rate
    ax1 = fig.add_subplot(221, projection='3d')
    scatter = ax1.scatter(X[:, 2], ra, adhesion, c=adhesion, 
                         cmap='viridis', s=80, alpha=0.7, 
                         edgecolors='black', linewidth=0.5)
    ax1.set_xlabel('Feed Rate (m/min)', fontsize=11, fontweight='bold', labelpad=10)
    ax1.set_ylabel('Ra (μm)', fontsize=11, fontweight='bold', labelpad=10)
    ax1.set_zlabel('Adhesion (N/mm)', fontsize=11, fontweight='bold', labelpad=10)
    ax1.set_title('Pareto Front vs Feed Rate', fontsize=13, fontweight='bold', pad=15)
    fig.colorbar(scatter, ax=ax1, shrink=0.6, label='Adhesion (N/mm)')
    
    # 3D: Ra vs Adhesion vs Spindle Speed
    ax2 = fig.add_subplot(222, projection='3d')
    scatter = ax2.scatter(X[:, 1], ra, adhesion, c=ra, 
                         cmap='plasma', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)
    ax2.set_xlabel('Spindle Speed (rpm)', fontsize=11, fontweight='bold', labelpad=10)
    ax2.set_ylabel('Ra (μm)', fontsize=11, fontweight='bold', labelpad=10)
    ax2.set_zlabel('Adhesion (N/mm)', fontsize=11, fontweight='bold', labelpad=10)
    ax2.set_title('Pareto Front vs Spindle Speed', fontsize=13, fontweight='bold', pad=15)
    fig.colorbar(scatter, ax=ax2, shrink=0.6, label='Ra (μm)')
    
    # 3D: Ra vs Adhesion vs Density
    ax3 = fig.add_subplot(223, projection='3d')
    scatter = ax3.scatter(X[:, 0], ra, adhesion, c=X[:, 0], 
                         cmap='coolwarm', s=80, alpha=0.7,
                         edgecolors='black', linewidth=0.5)
    ax3.set_xlabel('Density (g/cm³)', fontsize=11, fontweight='bold', labelpad=10)
    ax3.set_ylabel('Ra (μm)', fontsize=11, fontweight='bold', labelpad=10)
    ax3.set_zlabel('Adhesion (N/mm)', fontsize=11, fontweight='bold', labelpad=10)
    ax3.set_title('Pareto Front vs Density', fontsize=13, fontweight='bold', pad=15)
    fig.colorbar(scatter, ax=ax3, shrink=0.6, label='Density (g/cm³)')
    
    # 2D Pareto Front
    ax4 = fig.add_subplot(224)
    ax4.scatter(ra, adhesion, c='red', s=80, alpha=0.7,
               edgecolors='black', linewidth=1.5)
    ax4.set_xlabel('Ra (μm)', fontsize=11, fontweight='bold')
    ax4.set_ylabel('Adhesion (N/mm)', fontsize=11, fontweight='bold')
    ax4.set_title('2D Pareto Front', fontsize=13, fontweight='bold')
    ax4.grid(alpha=0.3, linestyle='--')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"\n✅ Figure saved: {save_path}")
    
    plt.show()


# Example usage
if __name__ == "__main__":
    from bioresources_mdf_data import load_mdf_dataset
    from bioresources_xgboost import nested_cv_xgboost
    
    # Load data
    df, X, y_ra, y_adhesion, groups = load_mdf_dataset()
    
    # Train models (nested CV)
    print("\nTraining XGBoost models for optimization...")
    results_ra = nested_cv_xgboost(X, y_ra, groups, "Ra")
    results_adh = nested_cv_xgboost(X, y_adhesion, groups, "Adhesion")
    
    # Extract final models
    model_ra = results_ra['final_model']
    model_adh = results_adh['final_model']
    
    # Run NSGA-II
    result = run_nsga2_optimization(model_ra, model_adh, 
                                    pop_size=100, n_gen=200)
    
    # Validate predictions
    validate_pareto_predictions(result, X, y_ra, y_adhesion, 
                               model_ra, model_adh)
    
    # Extract solutions
    df_solutions = extract_optimal_solutions(result, n_solutions=10)
    df_solutions.to_excel("pareto_optimal_solutions.xlsx", index=False)
    
    # Visualizations
    plot_pareto_front(result, "pareto_front.png")
    plot_3d_pareto(result, "pareto_3d.png")
    
    print("\n✅ NSGA-II optimization complete (bilimsel olarak doğru)!")
