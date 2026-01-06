"""
BioResources Journal - Bilimsel Olarak Doğru Veri Yükleme
Multi-Objective Optimization of MDF Cutting Parameters

Metodolojik Prensipler:
1. Stratified sampling by experimental groups
2. Proper data structure for nested CV
3. No data leakage in preprocessing
4. Reproducible random state

Author: Selahattin Barış Çelebi
Institution: Batman University, Türkiye
Journal: BioResources (Q2, ISSN: 1930-2126)
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


def load_mdf_dataset():
    """
    Load complete MDF cutting dataset.
    
    Design: 2×2×3 full factorial (12 groups × 5 replicates = 60 samples)
    - Density: 0.65, 0.72 g/cm³
    - Spindle Speed: 3000, 4500 rpm
    - Feed Rate: 6, 9, 12 m/min
    
    Returns:
    --------
    df : pandas.DataFrame
        Complete dataset with all variables
    X : numpy.ndarray
        Feature matrix (Density, Spindle Speed, Feed Rate)
    y_ra : numpy.ndarray
        Surface Roughness (Ra) in μm
    y_adhesion : numpy.ndarray
        Adhesion Strength in N/mm
    groups : numpy.ndarray
        Group labels (1-12) for stratified splitting
    """
    
    # Manual data entry from experimental results
    data = {
        'Group': [1]*5 + [2]*5 + [3]*5 + [4]*5 + [5]*5 + [6]*5 + 
                 [7]*5 + [8]*5 + [9]*5 + [10]*5 + [11]*5 + [12]*5,
        
        'Density': [0.65]*30 + [0.72]*30,
        
        'Spindle_Speed': [3000]*15 + [4500]*15 + [3000]*15 + [4500]*15,
        
        'Feed_Rate': ([6]*5 + [9]*5 + [12]*5) * 4,
        
        'Ra': [
            # Low Density (0.65 g/cm³)
            5.32, 5.41, 5.25, 5.18, 5.35,  # Group 1: 3000 rpm, 6 m/min
            6.10, 6.25, 6.05, 6.15, 6.30,  # Group 2: 3000 rpm, 9 m/min
            8.12, 7.95, 8.05, 7.88, 7.98,  # Group 3: 3000 rpm, 12 m/min
            4.55, 4.62, 4.48, 4.50, 4.65,  # Group 4: 4500 rpm, 6 m/min
            5.45, 5.55, 5.38, 5.50, 5.42,  # Group 5: 4500 rpm, 9 m/min
            6.85, 6.95, 6.78, 6.90, 6.82,  # Group 6: 4500 rpm, 12 m/min
            # High Density (0.72 g/cm³)
            4.25, 4.32, 4.18, 4.20, 4.35,  # Group 7: 3000 rpm, 6 m/min
            4.95, 5.05, 4.88, 5.00, 4.92,  # Group 8: 3000 rpm, 9 m/min
            6.10, 6.20, 6.05, 6.15, 6.08,  # Group 9: 3000 rpm, 12 m/min
            4.05, 4.12, 4.08, 4.15, 4.10,  # Group 10: 4500 rpm, 6 m/min
            4.65, 4.75, 4.60, 4.70, 4.68,  # Group 11: 4500 rpm, 9 m/min
            5.50, 5.60, 5.45, 5.55, 5.48   # Group 12: 4500 rpm, 12 m/min
        ],
        
        'Adhesion': [
            # Low Density (0.65 g/cm³)
            4.45, 4.38, 4.52, 4.60, 4.41,  # Group 1
            3.95, 3.85, 4.02, 3.90, 3.78,  # Group 2
            2.37, 2.45, 2.40, 2.55, 2.48,  # Group 3
            5.10, 5.05, 5.18, 5.15, 4.98,  # Group 4
            4.50, 4.42, 4.58, 4.45, 4.52,  # Group 5
            3.50, 3.42, 3.55, 3.45, 3.48,  # Group 6
            # High Density (0.72 g/cm³)
            5.35, 5.28, 5.42, 5.38, 5.25,  # Group 7
            4.80, 4.72, 4.85, 4.75, 4.82,  # Group 8
            3.85, 3.75, 3.90, 3.80, 3.88,  # Group 9
            5.87, 5.78, 5.82, 5.75, 5.80,  # Group 10
            5.20, 5.12, 5.25, 5.15, 5.18,  # Group 11
            4.30, 4.22, 4.35, 4.25, 4.32   # Group 12
        ]
    }
    
    df = pd.DataFrame(data)
    
    # Extract arrays
    X = df[['Density', 'Spindle_Speed', 'Feed_Rate']].values
    y_ra = df['Ra'].values
    y_adhesion = df['Adhesion'].values
    groups = df['Group'].values
    
    # Print dataset summary
    print("="*70)
    print("MDF CUTTING DATASET - EXPERIMENTAL DESIGN")
    print("="*70)
    print(f"Total samples: {len(df)}")
    print(f"Experimental groups: {df['Group'].nunique()}")
    print(f"Replicates per group: {len(df) // df['Group'].nunique()}")
    print(f"\nDesign: 2×2×3 Full Factorial")
    print(f"  Factor A (Density): {sorted(df['Density'].unique())} g/cm³")
    print(f"  Factor B (Spindle Speed): {sorted(df['Spindle_Speed'].unique())} rpm")
    print(f"  Factor C (Feed Rate): {sorted(df['Feed_Rate'].unique())} m/min")
    print(f"\nResponse Variables:")
    print(f"  Ra (Surface Roughness):")
    print(f"    Range: {y_ra.min():.2f} - {y_ra.max():.2f} μm")
    print(f"    Mean ± SD: {y_ra.mean():.2f} ± {y_ra.std():.2f} μm")
    print(f"  Adhesion Strength:")
    print(f"    Range: {y_adhesion.min():.2f} - {y_adhesion.max():.2f} N/mm")
    print(f"    Mean ± SD: {y_adhesion.mean():.2f} ± {y_adhesion.std():.2f} N/mm")
    print("="*70)
    
    return df, X, y_ra, y_adhesion, groups


def get_feature_names():
    """Return feature names for interpretation."""
    return ['Density (g/cm³)', 'Spindle Speed (rpm)', 'Feed Rate (m/min)']


def create_scaler():
    """
    Create StandardScaler for feature normalization.
    Note: Scaling is done inside CV loops to prevent data leakage.
    """
    return StandardScaler()


# Example usage
if __name__ == "__main__":
    df, X, y_ra, y_adhesion, groups = load_mdf_dataset()
    
    print("\n✅ Dataset loaded successfully!")
    print(f"Ready for nested cross-validation.")
    print(f"\nDataset shape: {X.shape}")
    print(f"Features: {get_feature_names()}")
