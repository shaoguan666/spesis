"""
SVD Imputation for Sepsis Prediction
====================================
填充策略：基于奇异值分解(SVD)的矩阵分解插补
使用低秩矩阵近似

适用数据集：
- PhysioNet_A: PhysioNet Challenge 2019 Dataset A
- PhysioNet_B: PhysioNet Challenge 2019 Dataset B
- FHC: First Hospital of China Dataset
"""

import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.impute import SimpleImputer
import os
import warnings
warnings.filterwarnings('ignore')

# ========================================
# Configuration
# ========================================

INPUT_DIR = 'Outputs/final_res'
OUTPUT_DIR = 'imputed_data/svd'

DATASET_NAMES = [
    'PhysioNet_A',
    'PhysioNet_B',
    'FHC'
]

# 数据集类型（只有train和test，没有val）
DATASET_TYPES = ['train_set', 'test_set']

# SVD parameters
N_COMPONENTS = None  # Will be set adaptively (min(n_samples, n_features) - 1)
MAX_ITER = 100
TOLERANCE = 1e-4


# ========================================
# SVD Imputation Function
# ========================================

def impute_svd(df, n_components=None, max_iter=100, tol=1e-4, verbose=False):
    """
    SVD-based matrix factorization imputation

    Algorithm:
    1. Initialize missing values with column mean
    2. Repeat until convergence:
       a. Apply SVD to get low-rank approximation
       b. Update missing values with approximated values
       c. Check convergence

    Args:
        df: DataFrame with missing values
        n_components: Number of SVD components (None = auto)
        max_iter: Maximum iterations
        tol: Convergence tolerance
        verbose: Print progress

    Returns:
        df_imputed: DataFrame with imputed values
        stats: Dictionary with statistics
    """
    # 识别需要排除的列（ID、标签等）
    exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel', 'Hosp2ICU']

    # 识别数值列
    numeric_cols = [col for col in df.columns
                   if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]

    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found")

    # Extract numeric data
    X = df[numeric_cols].values
    n_samples, n_features = X.shape

    # Record missing before
    missing_before = np.isnan(X).sum()
    missing_mask = np.isnan(X)

    # Determine number of components
    if n_components is None:
        n_components = min(n_samples, n_features) - 1
        # Cap at reasonable value
        n_components = min(n_components, 50)

    if verbose:
        print(f"      Using {n_components} SVD components")

    # Step 1: Initialize missing values with column mean
    X_filled = X.copy()
    col_means = np.nanmean(X, axis=0)
    for j in range(n_features):
        X_filled[missing_mask[:, j], j] = col_means[j]

    # Step 2: Iterative SVD imputation
    convergence_history = []

    for iteration in range(max_iter):
        X_old = X_filled.copy()

        # Apply SVD
        svd = TruncatedSVD(n_components=n_components, random_state=42)
        X_transformed = svd.fit_transform(X_filled)
        X_reconstructed = svd.inverse_transform(X_transformed)

        # Update only missing values
        X_filled[missing_mask] = X_reconstructed[missing_mask]

        # Check convergence
        change = np.linalg.norm(X_filled - X_old, 'fro') / np.linalg.norm(X_old, 'fro')
        convergence_history.append(change)

        if verbose and iteration % 10 == 0:
            print(f"        Iteration {iteration}: change = {change:.6f}")

        if change < tol:
            if verbose:
                print(f"        Converged at iteration {iteration}")
            break

    # Create output dataframe
    df_imputed = df.copy()
    df_imputed[numeric_cols] = X_filled

    # Record missing after
    missing_after = df_imputed[numeric_cols].isna().sum().sum()

    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after,
        'n_components': n_components,
        'n_iterations': len(convergence_history),
        'final_change': convergence_history[-1] if convergence_history else 0,
        'converged': len(convergence_history) < max_iter
    }

    return df_imputed, stats


# ========================================
# Main Function
# ========================================

def main():
    """主函数：批量SVD插补，处理 train/test/val 数据集"""

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Log file
    log_file = os.path.join(OUTPUT_DIR, 'svd_imputation_log.txt')
    log = []

    print("="*80)
    print("SVD Imputation for Sepsis Prediction")
    print("从 final_res 文件夹读取 train/test/val 数据集")
    print("="*80)
    print(f"Parameters: max_iter={MAX_ITER}, tol={TOLERANCE}")

    # 遍历所有数据集和所有类型
    for dataset_name in DATASET_NAMES:
        for dataset_type in DATASET_TYPES:
            print(f"\n{'='*80}")
            print(f"Dataset: {dataset_name} - {dataset_type}")
            print(f"{'='*80}")

            log.append(f"\n{'='*80}")
            log.append(f"Dataset: {dataset_name} - {dataset_type}")

            # Construct input filename
            input_filename = f"{dataset_name}_{dataset_type}.csv"
            input_path = os.path.join(INPUT_DIR, input_filename)

            # Check if file exists
            if not os.path.exists(input_path):
                print(f"  [ERROR] File not found: {input_filename}")
                log.append(f"  File not found: {input_filename}")
                continue

            # Load data
            try:
                df = pd.read_csv(input_path)
                print(f"  Loaded data: {df.shape}")

                # SVD imputation
                df_imputed, stats = impute_svd(
                    df,
                    n_components=N_COMPONENTS,
                    max_iter=MAX_ITER,
                    tol=TOLERANCE,
                    verbose=False  # 关闭详细输出以加快速度
                )

                # Print statistics
                print(f"  Missing before: {stats['missing_before']}")
                print(f"  Missing after: {stats['missing_after']}")
                print(f"  Filled count: {stats['filled_count']}")
                print(f"  SVD components: {stats['n_components']}")
                print(f"  Iterations: {stats['n_iterations']}")
                print(f"  Converged: {stats['converged']}")

                # Verify
                if stats['missing_after'] > 0:
                    print(f"  [WARNING]  Warning: {stats['missing_after']} missing values remain!")
                else:
                    print(f"  [OK] All missing values imputed")

                # Log
                log.append(f"  Missing before: {stats['missing_before']}")
                log.append(f"  Missing after: {stats['missing_after']}")
                log.append(f"  Filled count: {stats['filled_count']}")
                log.append(f"  Components: {stats['n_components']}")
                log.append(f"  Iterations: {stats['n_iterations']}")

                # Save file
                output_filename = f"{dataset_name}_{dataset_type}_svd.csv"
                output_path = os.path.join(OUTPUT_DIR, output_filename)
                df_imputed.to_csv(output_path, index=False)

                print(f"  [OK] Saved: {output_filename}")
                log.append(f"  Output file: {output_filename}")

            except Exception as e:
                print(f"  [ERROR] Processing failed: {e}")
                log.append(f"  Processing failed - {e}")
                import traceback
                traceback.print_exc()

    # Save log
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log))

    print(f"\n{'='*80}")
    print("[OK] All datasets processed!")
    print(f"[OK] Log saved: {log_file}")
    print(f"[OK] Output directory: {OUTPUT_DIR}")
    print(f"{'='*80}")

    # Count generated files
    generated_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]
    print(f"\nGenerated files: {len(generated_files)}")
    print(f"Expected files: {len(DATASET_NAMES) * len(DATASET_TYPES)}")


# ========================================
# Run
# ========================================

if __name__ == '__main__':
    main()
