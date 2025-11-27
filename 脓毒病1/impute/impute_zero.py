"""
Zero Imputation for Sepsis Prediction
======================================
填充策略：将所有缺失值替换为0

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
OUTPUT_DIR = 'imputed_data/zero'

DATASET_NAMES = [
    'PhysioNet_A',
    'PhysioNet_B',
    'FHC'
]

# 数据集类型（只有train和test，没有val）
DATASET_TYPES = ['train_set', 'test_set']


# ========================================
# Zero Imputation Function
# ========================================

def impute_zero(df):
    """
    零值插补：将所有缺失值替换为0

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
    exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel', 'Hosp2ICU']
    numeric_cols = [col for col in df.columns
                   if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]

    # 对所有数值列进行0填充
    df_imputed[numeric_cols] = df_imputed[numeric_cols].fillna(0)

    # 记录填充后的缺失值数量
    missing_after = df_imputed.isna().sum().sum()

    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after
    }

    return df_imputed, stats


# ========================================
# Main Function
# ========================================

def main():
    """主函数：批量进行零值插补，处理 train/test/val 数据集"""

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 日志记录
    log_file = os.path.join(OUTPUT_DIR, 'zero_imputation_log.txt')
    log = []

    print("="*80)
    print("Zero Imputation for Sepsis Prediction")
    print("从 final_res 文件夹读取 train/test/val 数据集")
    print("="*80)

    # 遍历所有数据集和所有类型
    for dataset_name in DATASET_NAMES:
        for dataset_type in DATASET_TYPES:
            print(f"\n{'='*80}")
            print(f"Dataset: {dataset_name} - {dataset_type}")
            print(f"{'='*80}")

            log.append(f"\n{'='*80}")
            log.append(f"Dataset: {dataset_name} - {dataset_type}")

            # 构建输入文件名
            input_filename = f"{dataset_name}_{dataset_type}.csv"
            input_path = os.path.join(INPUT_DIR, input_filename)

            # 检查文件是否存在
            if not os.path.exists(input_path):
                print(f"  [ERROR] File not found: {input_filename}")
                log.append(f"  File not found: {input_filename}")
                continue

            # 加载数据
            try:
                df = pd.read_csv(input_path)
                print(f"  Loaded data: {df.shape}")

                # 零值插补
                df_imputed, stats = impute_zero(df)

                # 打印统计信息
                print(f"  Missing before: {stats['missing_before']}")
                print(f"  Missing after: {stats['missing_after']}")
                print(f"  Filled count: {stats['filled_count']}")

                # 验证
                if stats['missing_after'] > 0:
                    print(f"  [WARNING]  Warning: {stats['missing_after']} missing values remain!")
                else:
                    print(f"  [OK] All missing values imputed")

                # 记录日志
                log.append(f"  Missing before: {stats['missing_before']}")
                log.append(f"  Missing after: {stats['missing_after']}")
                log.append(f"  Filled count: {stats['filled_count']}")

                # 保存文件
                output_filename = f"{dataset_name}_{dataset_type}_zero.csv"
                output_path = os.path.join(OUTPUT_DIR, output_filename)
                df_imputed.to_csv(output_path, index=False)

                print(f"  [OK] Saved: {output_filename}")
                log.append(f"  Output file: {output_filename}")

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
