"""
KNN Imputation for Sepsis Prediction
=====================================
填充策略：基于K近邻的插补方法
使用sklearn的KNNImputer

适用数据集：
- PhysioNet_A: PhysioNet Challenge 2019 Dataset A
- PhysioNet_B: PhysioNet Challenge 2019 Dataset B
- FHC: First Hospital of China Dataset
"""

import pandas as pd
import numpy as np
from sklearn.impute import KNNImputer
import os
import warnings
warnings.filterwarnings('ignore')

# ========================================
# Configuration
# ========================================

INPUT_DIR = 'Outputs/final_res'
OUTPUT_DIR = 'imputed_data/knn'

DATASET_NAMES = [
    'PhysioNet_A',
    'PhysioNet_B',
    'FHC'
]

# 数据集类型（只有train和test，没有val）
DATASET_TYPES = ['train_set', 'test_set']

# KNN parameters
N_NEIGHBORS = 5  # Number of neighbors to use
WEIGHTS = 'uniform'  # 'uniform' or 'distance'


# ========================================
# KNN Imputation Function
# ========================================

def impute_knn(df, n_neighbors=5, weights='uniform'):
    """
    KNN Imputation using sklearn

    Args:
        df: DataFrame with missing values
        n_neighbors: Number of neighbors to use
        weights: 'uniform' or 'distance'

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

    # Record missing before
    missing_before = df[numeric_cols].isna().sum().sum()

    # Apply KNN imputation
    imputer = KNNImputer(
        n_neighbors=n_neighbors,
        weights=weights,
        metric='nan_euclidean'  # Handle missing values in distance calculation
    )

    # Impute
    X_imputed = imputer.fit_transform(df[numeric_cols])

    # Create output dataframe
    df_imputed = df.copy()
    df_imputed[numeric_cols] = X_imputed

    # Record missing after
    missing_after = df_imputed[numeric_cols].isna().sum().sum()

    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after,
        'n_neighbors': n_neighbors,
        'weights': weights
    }

    return df_imputed, stats


# ========================================
# Main Function
# ========================================

def main():
    """主函数：批量KNN插补，处理 train/test 数据集
    修复数据泄漏问题：test_set 使用 train_set 训练的 imputer
    """

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Log file
    log_file = os.path.join(OUTPUT_DIR, 'knn_imputation_log.txt')
    log = []

    print("="*80)
    print("KNN Imputation for Sepsis Prediction (Fixed Data Leakage)")
    print("从 final_res 文件夹读取 train/test 数据集")
    print("修复：test_set 使用 train_set 训练的 imputer")
    print("="*80)
    print(f"Parameters: n_neighbors={N_NEIGHBORS}, weights={WEIGHTS}")

    # 遍历所有数据集
    for dataset_name in DATASET_NAMES:
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*80}")

        log.append(f"\n{'='*80}")
        log.append(f"Dataset: {dataset_name}")

        # Step 1: 处理 train_set 并训练 imputer
        train_filename = f"{dataset_name}_train_set.csv"
        train_path = os.path.join(INPUT_DIR, train_filename)

        if not os.path.exists(train_path):
            print(f"  [ERROR] Train file not found: {train_filename}")
            log.append(f"  Train file not found: {train_filename}")
            continue

        try:
            # 加载训练集
            train_df = pd.read_csv(train_path)
            print(f"\n  Processing train_set:")
            print(f"    Loaded data: {train_df.shape}")

            # 识别数值列
            exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel', 'Hosp2ICU']
            numeric_cols = [col for col in train_df.columns
                           if col not in exclude_cols and train_df[col].dtype in [np.float64, np.int64]]

            # Record missing before
            missing_before = train_df[numeric_cols].isna().sum().sum()

            # 训练 KNN imputer
            imputer = KNNImputer(
                n_neighbors=N_NEIGHBORS,
                weights=WEIGHTS,
                metric='nan_euclidean'
            )

            # Fit and transform train data
            X_train_imputed = imputer.fit_transform(train_df[numeric_cols])

            # Create output dataframe
            train_imputed = train_df.copy()
            train_imputed[numeric_cols] = X_train_imputed

            # Record missing after
            missing_after = train_imputed[numeric_cols].isna().sum().sum()

            # Print statistics
            print(f"    Missing before: {missing_before}")
            print(f"    Missing after: {missing_after}")
            print(f"    Filled count: {missing_before - missing_after}")

            # Verify
            if missing_after > 0:
                print(f"    [WARNING] Warning: {missing_after} missing values remain!")
            else:
                print(f"    [OK] All missing values imputed")

            # Log
            log.append(f"  train_set:")
            log.append(f"    Missing before: {missing_before}")
            log.append(f"    Missing after: {missing_after}")
            log.append(f"    Filled count: {missing_before - missing_after}")

            # Save file
            train_output = f"{dataset_name}_train_set_knn.csv"
            train_output_path = os.path.join(OUTPUT_DIR, train_output)
            train_imputed.to_csv(train_output_path, index=False)
            print(f"    [OK] Saved: {train_output}")
            log.append(f"    Output file: {train_output}")

            # Step 2: 使用训练好的 imputer 处理 test_set
            test_filename = f"{dataset_name}_test_set.csv"
            test_path = os.path.join(INPUT_DIR, test_filename)

            if not os.path.exists(test_path):
                print(f"  [ERROR] Test file not found: {test_filename}")
                log.append(f"  Test file not found: {test_filename}")
                continue

            # 加载测试集
            test_df = pd.read_csv(test_path)
            print(f"\n  Processing test_set (using trained imputer):")
            print(f"    Loaded data: {test_df.shape}")

            # Record missing before
            missing_before_test = test_df[numeric_cols].isna().sum().sum()

            # Transform test data (不调用 fit)
            X_test_imputed = imputer.transform(test_df[numeric_cols])

            # Create output dataframe
            test_imputed = test_df.copy()
            test_imputed[numeric_cols] = X_test_imputed

            # Record missing after
            missing_after_test = test_imputed[numeric_cols].isna().sum().sum()

            # Print statistics
            print(f"    Missing before: {missing_before_test}")
            print(f"    Missing after: {missing_after_test}")
            print(f"    Filled count: {missing_before_test - missing_after_test}")
            print(f"    [INFO] Used trained imputer from train_set")

            # Verify
            if missing_after_test > 0:
                print(f"    [WARNING] Warning: {missing_after_test} missing values remain!")
            else:
                print(f"    [OK] All missing values imputed")

            # Log
            log.append(f"  test_set:")
            log.append(f"    Missing before: {missing_before_test}")
            log.append(f"    Missing after: {missing_after_test}")
            log.append(f"    Filled count: {missing_before_test - missing_after_test}")
            log.append(f"    Used trained imputer from train_set")

            # Save file
            test_output = f"{dataset_name}_test_set_knn.csv"
            test_output_path = os.path.join(OUTPUT_DIR, test_output)
            test_imputed.to_csv(test_output_path, index=False)
            print(f"    [OK] Saved: {test_output}")
            log.append(f"    Output file: {test_output}")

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
