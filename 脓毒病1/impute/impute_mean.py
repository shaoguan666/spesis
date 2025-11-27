"""
Mean Imputation for Sepsis Prediction
=====================================
填充策略：用每列的均值填充该列的缺失值

适用数据集：
- PhysioNet_A: PhysioNet Challenge 2019 Dataset A
- PhysioNet_B: PhysioNet Challenge 2019 Dataset B
- FHC: First Hospital of China Dataset

修改说明：
- 读取 final_res 文件夹下的 train/test/val 数据集
- 对每个数据集分别进行插补
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')

# ========================================
# Configuration
# ========================================

INPUT_DIR = 'Outputs/final_res'
OUTPUT_DIR = 'imputed_data/mean'

DATASET_NAMES = [
    'PhysioNet_A',
    'PhysioNet_B',
    'FHC'
]

# 数据集类型（只有train和test，没有val）
DATASET_TYPES = ['train_set', 'test_set']


# ========================================
# Mean Imputation Function
# ========================================

def impute_mean(df):
    """
    均值插补：用每列的均值填充该列的缺失值

    Args:
        df: DataFrame - 带缺失值的数据

    Returns:
        df_imputed: DataFrame - 填充后的数据
        stats: dict - 统计信息
    """
    df_imputed = df.copy()

    # 记录填充前的缺失值数量
    missing_before = df.isna().sum().sum()

    # 识别数值列（排除标识列）
    exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel']
    numeric_cols = [col for col in df.columns
                   if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]

    # 对每列用该列的均值填充
    fill_values = {}
    for col in numeric_cols:
        col_mean = df[col].mean()  # 计算非缺失值的均值
        df_imputed[col] = df_imputed[col].fillna(col_mean)
        fill_values[col] = col_mean

    # 记录填充后的缺失值数量
    missing_after = df_imputed.isna().sum().sum()

    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after,
        'fill_values': fill_values  # 每列的填充值（用于调试）
    }

    return df_imputed, stats


def impute_mean_with_stats(df, fill_values=None):
    """
    均值插补：用提供的统计值或该列的均值填充缺失值
    （修复版本 - 支持使用外部统计信息）

    Args:
        df: DataFrame - 带缺失值的数据
        fill_values: dict - 每列的填充值（如果为None，则计算当前数据的均值）

    Returns:
        df_imputed: DataFrame - 填充后的数据
        stats: dict - 统计信息
        fill_values: dict - 使用的填充值
    """
    df_imputed = df.copy()

    # 记录填充前的缺失值数量
    missing_before = df.isna().sum().sum()

    # 识别数值列（排除标识列）
    exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel']
    numeric_cols = [col for col in df.columns
                   if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]

    # 如果没有提供填充值，计算当前数据的均值
    if fill_values is None:
        fill_values = {}
        for col in numeric_cols:
            col_mean = df[col].mean()  # 计算非缺失值的均值
            fill_values[col] = col_mean

    # 使用提供的或计算的填充值进行填充
    for col in numeric_cols:
        if col in fill_values:
            df_imputed[col] = df_imputed[col].fillna(fill_values[col])

    # 记录填充后的缺失值数量
    missing_after = df_imputed.isna().sum().sum()

    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after,
    }

    return df_imputed, stats, fill_values


# ========================================
# Main Function
# ========================================

def main():
    """主函数：批量进行均值插补，处理 train/test 数据集
    修复数据泄漏问题：test_set 使用 train_set 的统计信息
    """

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 日志记录
    log_file = os.path.join(OUTPUT_DIR, 'mean_imputation_log.txt')
    log = []

    print("="*80)
    print("Mean Imputation for Sepsis Prediction (Fixed Data Leakage)")
    print("从 final_res 文件夹读取 train/test 数据集")
    print("修复：test_set 使用 train_set 的统计信息")
    print("="*80)

    # 遍历所有数据集
    for dataset_name in DATASET_NAMES:
        print(f"\n{'='*80}")
        print(f"Dataset: {dataset_name}")
        print(f"{'='*80}")

        log.append(f"\n{'='*80}")
        log.append(f"Dataset: {dataset_name}")

        # Step 1: 处理 train_set 并保存统计信息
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

            # 均值插补（计算统计信息）
            train_imputed, train_stats, fill_values = impute_mean_with_stats(train_df, fill_values=None)

            # 打印统计信息
            print(f"    Missing before: {train_stats['missing_before']}")
            print(f"    Missing after: {train_stats['missing_after']}")
            print(f"    Filled count: {train_stats['filled_count']}")

            # 验证
            if train_stats['missing_after'] > 0:
                print(f"    [WARNING] Warning: {train_stats['missing_after']} missing values remain!")
            else:
                print(f"    [OK] All missing values imputed")

            # 记录日志
            log.append(f"  train_set:")
            log.append(f"    Missing before: {train_stats['missing_before']}")
            log.append(f"    Missing after: {train_stats['missing_after']}")
            log.append(f"    Filled count: {train_stats['filled_count']}")

            # 保存训练集
            train_output = f"{dataset_name}_train_set_mean.csv"
            train_output_path = os.path.join(OUTPUT_DIR, train_output)
            train_imputed.to_csv(train_output_path, index=False)
            print(f"    [OK] Saved: {train_output}")
            log.append(f"    Output file: {train_output}")

            # Step 2: 使用 train_set 的统计信息处理 test_set
            test_filename = f"{dataset_name}_test_set.csv"
            test_path = os.path.join(INPUT_DIR, test_filename)

            if not os.path.exists(test_path):
                print(f"  [ERROR] Test file not found: {test_filename}")
                log.append(f"  Test file not found: {test_filename}")
                continue

            # 加载测试集
            test_df = pd.read_csv(test_path)
            print(f"\n  Processing test_set (using train statistics):")
            print(f"    Loaded data: {test_df.shape}")

            # 使用训练集的统计信息进行插补
            test_imputed, test_stats, _ = impute_mean_with_stats(test_df, fill_values=fill_values)

            # 打印统计信息
            print(f"    Missing before: {test_stats['missing_before']}")
            print(f"    Missing after: {test_stats['missing_after']}")
            print(f"    Filled count: {test_stats['filled_count']}")
            print(f"    [INFO] Used train_set statistics for imputation")

            # 验证
            if test_stats['missing_after'] > 0:
                print(f"    [WARNING] Warning: {test_stats['missing_after']} missing values remain!")
            else:
                print(f"    [OK] All missing values imputed")

            # 记录日志
            log.append(f"  test_set:")
            log.append(f"    Missing before: {test_stats['missing_before']}")
            log.append(f"    Missing after: {test_stats['missing_after']}")
            log.append(f"    Filled count: {test_stats['filled_count']}")
            log.append(f"    Used train_set statistics")

            # 保存测试集
            test_output = f"{dataset_name}_test_set_mean.csv"
            test_output_path = os.path.join(OUTPUT_DIR, test_output)
            test_imputed.to_csv(test_output_path, index=False)
            print(f"    [OK] Saved: {test_output}")
            log.append(f"    Output file: {test_output}")

        except Exception as e:
            print(f"  [ERROR] Processing failed: {e}")
            log.append(f"  Processing failed - {e}")
            import traceback
            traceback.print_exc()

    # 保存日志
    with open(log_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(log))

    print(f"\n{'='*80}")
    print("[OK] All datasets processed!")
    print(f"[OK] Log saved: {log_file}")
    print(f"[OK] Output directory: {OUTPUT_DIR}")
    print(f"{'='*80}")

    # 统计生成的文件
    generated_files = [f for f in os.listdir(OUTPUT_DIR) if f.endswith('.csv')]
    print(f"\nGenerated files: {len(generated_files)}")
    print(f"Expected files: {len(DATASET_NAMES) * len(DATASET_TYPES)}")


# ========================================
# Run
# ========================================

if __name__ == '__main__':
    np.random.seed(42)
    main()
