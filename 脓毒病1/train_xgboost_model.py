import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, confusion_matrix
from tqdm import tqdm
import warnings
import sys
import argparse
import os
import pickle

warnings.filterwarnings('ignore')

# ==================== 1. 数据加载和预处理 (无变动) ====================
def load_and_preprocess_data():
    """加载并预处理所有三个数据集：PhysioNet-A, PhysioNet-B, FHC"""
    # --- 创建虚拟数据 ---
    if not os.path.exists('OriginData'):
        print("警告: 未找到 'OriginData' 文件夹，正在创建虚拟数据...")
        os.makedirs('OriginData')
        
        # 创建 PhysioNet 虚拟数据
        total_patients = 500
        records_per_patient = np.random.randint(10, 50, total_patients)
        patient_ids = np.repeat(range(total_patients), records_per_patient)
        dummy_physionet = pd.DataFrame({
            'Patient_ID': patient_ids, 'Hour': np.concatenate([range(n) for n in records_per_patient]),
            'SepsisLabel': np.random.choice([0, 1], len(patient_ids), p=[0.9, 0.1]),
            'Feature1': np.random.rand(len(patient_ids)) * 100, 'Feature2': np.random.rand(len(patient_ids)) * 50,
            'Age': np.repeat(np.random.randint(20, 80, total_patients), records_per_patient),
            'Gender': np.repeat(np.random.randint(0, 2, total_patients), records_per_patient),
            'Unit1': 0, 'Unit2': 0, 'HospAdmTime': 0, 'ICULOS': 0, 'EtCO2': np.nan,
        })
        dummy_physionet.loc[dummy_physionet.groupby('Patient_ID')['SepsisLabel'].cumsum() > 0, 'SepsisLabel'] = 1
        dummy_physionet.to_csv('OriginData/PhysioNet_A.csv', index=False)
        dummy_physionet.to_csv('OriginData/PhysioNet_B.csv', index=False)
        
        # 创建 FHC 虚拟数据
        dummy_fhc = dummy_physionet.copy().drop(columns=['Unit1', 'Unit2', 'EtCO2'])
        dummy_fhc.rename(columns={'Feature1': 'BUN', 'Feature2': 'Ca++'}, inplace=True)
        dummy_fhc['FiO2'] = np.random.rand(len(dummy_fhc))
        dummy_fhc.to_csv('OriginData/FHCData.csv', index=False)

    # --- 加载真实数据 ---
    PhysioNet_A = pd.read_csv('OriginData/PhysioNet_A.csv')
    PhysioNet_B = pd.read_csv('OriginData/PhysioNet_B.csv')
    FHC = pd.read_csv('OriginData/FHCData.csv')
    
    # --- 数据预处理 ---
    physionet_drop = {'Unnamed: 0', 'Age', 'Gender', 'Unit1', 'Unit2', 'HospAdmTime', 'ICULOS', 'EtCO2'}
    PhysioNet_A = PhysioNet_A.drop(columns=physionet_drop, errors='ignore')
    PhysioNet_B = PhysioNet_B.drop(columns=physionet_drop, errors='ignore')
    
    fhc_drop = {'Unnamed: 0', 'Gender', 'ICULOS', 'BUN', 'Ca++', 'FiO2', 'HCO3', 'SO2', 'Troponinl', 'urine output', 'Hosp2ICU'}
    FHC = FHC.drop(columns=fhc_drop, errors='ignore')
    
    return PhysioNet_A, PhysioNet_B, FHC


# ==================== 2. 论文核心下采样算法 (无变动) ====================
def patient_down_sampling_fast(patient_df, threshold_ratio=0.8):
    """对单个病人的数据执行高效的下采样"""
    if patient_df.empty:
        return patient_df
    
    patient_df = patient_df.sort_values('Hour').reset_index(drop=True)
    feature_cols = [col for col in patient_df.columns if col not in ['Patient_ID', 'Hour', 'SepsisLabel']]
    
    if not feature_cols:
        return pd.DataFrame(columns=patient_df.columns)
    
    total_features = len(feature_cols)
    threshold = int(threshold_ratio * total_features)
    
    patient_df[feature_cols] = patient_df[feature_cols].fillna(method='ffill')
    feature_matrix = patient_df[feature_cols].notna().values.astype(np.int8)
    
    selected_indices = []
    block_start = 0
    n_rows = len(patient_df)
    
    while block_start < n_rows:
        block_matrix = feature_matrix[block_start:]
        cumulative_mask = np.maximum.accumulate(block_matrix, axis=0)
        collected_counts = cumulative_mask.sum(axis=1)
        
        threshold_met_indices = np.where(collected_counts >= threshold)[0]
        
        if threshold_met_indices.size > 0:
            select_pos = threshold_met_indices[0]
            selected_indices.append(block_start + select_pos)
            block_start += select_pos + 1
        else:
            if n_rows - 1 >= block_start:
                selected_indices.append(n_rows - 1)
            break
            
    return patient_df.iloc[selected_indices].reset_index(drop=True)


def down_sampling_fast(df, threshold_ratio=0.8):
    """对整个数据集执行下采样"""
    print(f"开始对数据集执行论文中的下采样算法...")
    grouped = df.groupby('Patient_ID')
    sampled_data = [patient_down_sampling_fast(patient_data, threshold_ratio) for _, patient_data in tqdm(grouped, desc="下采样进度")]
    
    print("下采样完成！")
    return pd.concat(sampled_data, ignore_index=True)


# ==================== 3. 按论文要求构建训练/测试集 (无变动) ====================
def create_paper_defined_split(down_sampled_df, pos_train_target, neg_train_target, test_ratio=1/9, random_state=42):
    """从下采样数据中，精确抽取指定数量的正负样本作为训练集，并按比例构建测试集。"""
    print("\n正在根据论文要求构建训练集和测试集...")
    
    pos_samples = down_sampled_df[down_sampled_df['SepsisLabel'] == 1]
    neg_samples = down_sampled_df[down_sampled_df['SepsisLabel'] == 0]
    
    print(f"下采样后总样本数: {len(down_sampled_df)} (正: {len(pos_samples)}, 负: {len(neg_samples)})")
    
    if len(pos_samples) < pos_train_target or len(neg_samples) < neg_train_target:
        raise ValueError("下采样后的样本不足，无法满足论文要求的训练集数量！")
        
    train_pos = pos_samples.sample(n=pos_train_target, random_state=random_state)
    train_neg = neg_samples.sample(n=neg_train_target, random_state=random_state)
    train_df = pd.concat([train_pos, train_neg]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    
    print(f"训练集构建完成: {len(train_df)}样本 (正: {len(train_pos)}, 负: {len(train_neg)})")
    
    remaining_pos = pos_samples.drop(train_pos.index)
    remaining_neg = neg_samples.drop(train_neg.index)
    
    train_size = len(train_df); test_size = int(train_size * test_ratio)
    train_pos_ratio = pos_train_target / train_size
    test_pos_count = int(test_size * train_pos_ratio); test_neg_count = test_size - test_pos_count
    
    if len(remaining_pos) < test_pos_count or len(remaining_neg) < test_neg_count:
        print("警告: 剩余样本不足以构建指定比例的测试集，将使用所有剩余样本。")
        test_df = pd.concat([remaining_pos, remaining_neg]).sample(frac=1, random_state=random_state).reset_index(drop=True)
    else:
        test_pos = remaining_pos.sample(n=test_pos_count, random_state=random_state)
        test_neg = remaining_neg.sample(n=test_neg_count, random_state=random_state)
        test_df = pd.concat([test_pos, test_neg]).sample(frac=1, random_state=random_state).reset_index(drop=True)

    print(f"测试集构建完成: {len(test_df)}样本 (正: {len(test_df[test_df.SepsisLabel==1])}, 负: {len(test_df[test_df.SepsisLabel==0])})")
    return train_df, test_df

# ==================== 4. 模型评估函数 (无变动) ====================
def evaluate_model(y_true, y_pred):
    """计算并打印模型评估指标"""
    accuracy = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
    
    results = {'PPV': ppv*100, 'NPV': npv*100, 'Accuracy': accuracy*100, 'Sensitivity': sensitivity*100, 
               'Specificity': specificity*100, 'F1': f1*100, 'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn}
    return pd.DataFrame([results])

# ==================== 5. ★ 修改后: PhysioNet A/B 实验流程 (增加保存功能) ====================
def run_paper_split_experiment(dataset_name, df, paper_pos_target, paper_neg_target, output_dir):
    """(用于PhysioNet) 执行固定划分实验，并保存数据集和模型。"""
    print("\n" + "="*80 + f"\n开始对 [{dataset_name}] 数据集进行【固定划分】实验" + "\n" + "="*80)
    
    df_down_sampled = down_sampling_fast(df.copy())
    
    try:
        train_df, test_df = create_paper_defined_split(
            df_down_sampled, pos_train_target=paper_pos_target, neg_train_target=paper_neg_target
        )
    except ValueError as e:
        print(f"错误: {e}"); return

    # 【新功能】保存训练集和测试集
    train_df.to_csv(os.path.join(output_dir, f'{dataset_name}_train_set.csv'), index=False)
    test_df.to_csv(os.path.join(output_dir, f'{dataset_name}_test_set.csv'), index=False)
    print(f"已将 {dataset_name} 的训练集和测试集保存至: {output_dir}")

    feature_cols = [col for col in train_df.columns if col not in ['Patient_ID', 'Hour', 'SepsisLabel']]
    X_train = train_df[feature_cols].fillna(0); y_train = train_df['SepsisLabel']
    X_test = test_df[feature_cols].fillna(0); y_test = test_df['SepsisLabel']
    
    print("\n正在使用论文指定的超参数训练XGBoost模型...")
    paper_params = {
        'n_estimators': 593, 'max_depth': 25, 'learning_rate': 0.084,
        'colsample_bytree': 0.6, 'subsample': 0.9, 'random_state': 42,
        'n_jobs': -1, 'use_label_encoder': False, 'eval_metric': 'logloss'
    }
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"计算出的 scale_pos_weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(**paper_params, scale_pos_weight=scale_pos_weight)
    model.fit(X_train, y_train)
    print("模型训练完成！")
    
    # 【新功能】保存模型
    model_path = os.path.join(output_dir, f'{dataset_name}_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"模型已保存至: {model_path}")
    
    print("\n在测试集上进行预测...")
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test, y_pred)
    
    print("\n--- 最终测试结果 ---"); print(results[['PPV', 'NPV', 'Accuracy', 'Sensitivity', 'Specificity', 'F1']].to_string(index=False))
    print("\n--- 混淆矩阵详情 ---"); print(f"  TP: {results['TP'].values[0]}, TN: {results['TN'].values[0]}, FP: {results['FP'].values[0]}, FN: {results['FN'].values[0]}")
    print("="*80 + "\n")

# ==================== 6. ★ 修改后: FHC 单次划分实验流程 ★ ====================
def run_fhc_single_split_experiment(df, output_dir, n_splits=5, target_fold_index=1, random_state=42):
    """(用于FHC) 不再交叉验证，直接使用第2折数据进行一次训练、测试，并保存结果。"""
    print("\n" + "="*80 + f"\n开始对 [FHC] 数据集进行【单次划分(使用第 {target_fold_index + 1} 折)】实验" + "\n" + "="*80)

    # 按病人ID进行分层K折划分
    patient_labels = df.groupby('Patient_ID')['SepsisLabel'].max()
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    
    # 获取所有划分，并选择指定的一折（第二折）
    try:
        all_splits = list(skf.split(patient_labels.index, patient_labels.values))
        train_idx, test_idx = all_splits[target_fold_index]
    except IndexError:
        print(f"错误: 目标折索引 {target_fold_index} 超出范围 (共 {n_splits} 折)。程序终止。")
        return
        
    print(f"已选择第 {target_fold_index + 1}/{n_splits} 折的数据进行训练和测试。")
    
    train_patients = patient_labels.index[train_idx]
    test_patients = patient_labels.index[test_idx]
    
    train_df = df[df['Patient_ID'].isin(train_patients)]
    test_df = df[df['Patient_ID'].isin(test_patients)]
    
    # 对训练集和测试集分别进行下采样
    train_df_sampled = down_sampling_fast(train_df.copy())
    test_df_sampled = down_sampling_fast(test_df.copy())

    # 【新功能】保存训练集和测试集
    train_df_sampled.to_csv(os.path.join(output_dir, 'FHC_train_set.csv'), index=False)
    test_df_sampled.to_csv(os.path.join(output_dir, 'FHC_test_set.csv'), index=False)
    print(f"已将 FHC 的训练集和测试集保存至: {output_dir}")

    feature_cols = [col for col in train_df_sampled.columns if col not in ['Patient_ID', 'Hour', 'SepsisLabel']]
    X_train = train_df_sampled[feature_cols].fillna(0); y_train = train_df_sampled['SepsisLabel']
    X_test = test_df_sampled[feature_cols].fillna(0); y_test = test_df_sampled['SepsisLabel']

    if (y_train == 1).sum() == 0:
        print("错误: 选定的训练折中没有正样本，无法训练模型。程序终止。")
        return

    print("\n正在使用论文指定的超参数训练XGBoost模型...")
    paper_params = {
        'n_estimators': 593, 'max_depth': 25, 'learning_rate': 0.084,
        'colsample_bytree': 0.6, 'subsample': 0.9, 'random_state': 42,
        'n_jobs': -1, 'use_label_encoder': False, 'eval_metric': 'logloss'
    }
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"计算出的 scale_pos_weight: {scale_pos_weight:.2f}")

    model = XGBClassifier(**paper_params, scale_pos_weight=scale_pos_weight)
    model.fit(X_train, y_train)
    print("模型训练完成！")
    
    # 【新功能】保存模型
    model_path = os.path.join(output_dir, 'FHC_model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"模型已保存至: {model_path}")

    print("\n在测试集上进行预测...")
    y_pred = model.predict(X_test)
    results = evaluate_model(y_test, y_pred)
    
    print("\n--- 最终测试结果 ---"); print(results[['PPV', 'NPV', 'Accuracy', 'Sensitivity', 'Specificity', 'F1']].to_string(index=False))
    print("\n--- 混淆矩阵详情 ---"); print(f"  TP: {results['TP'].values[0]}, TN: {results['TN'].values[0]}, FP: {results['FP'].values[0]}, FN: {results['FN'].values[0]}")
    print("="*80 + "\n")


# ==================== 7. 主程序入口 (已更新) ====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="运行复现论文的实验。")
    parser.add_argument('dataset', nargs='?', default='all', choices=['PhysioNet_A', 'PhysioNet_B', 'FHC', 'all'],
                        help="选择要运行实验的数据集 (默认: all)")
    args = parser.parse_args()

    # 【新功能】创建统一的输出目录
    FINAL_OUTPUT_DIR = 'Outputs/final_res'
    os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)
    print(f"所有输出文件将保存到: {FINAL_OUTPUT_DIR}")

    # 定义论文要求的PhysioNet样本数量
    PAPER_SAMPLE_COUNTS = {
        'PhysioNet_A': {'pos': 2587, 'neg': 1987},
        'PhysioNet_B': {'pos': 2121, 'neg': 1119}
    }
    
    # 加载所有数据
    PhysioNet_A, PhysioNet_B, FHC_data = load_and_preprocess_data()
    
    if args.dataset in ['PhysioNet_A', 'all']:
        run_paper_split_experiment(
            'PhysioNet_A', PhysioNet_A,
            paper_pos_target=PAPER_SAMPLE_COUNTS['PhysioNet_A']['pos'],
            paper_neg_target=PAPER_SAMPLE_COUNTS['PhysioNet_A']['neg'],
            output_dir=FINAL_OUTPUT_DIR
        )
    
    if args.dataset in ['PhysioNet_B', 'all']:
        run_paper_split_experiment(
            'PhysioNet_B', PhysioNet_B,
            paper_pos_target=PAPER_SAMPLE_COUNTS['PhysioNet_B']['pos'],
            paper_neg_target=PAPER_SAMPLE_COUNTS['PhysioNet_B']['neg'],
            output_dir=FINAL_OUTPUT_DIR
        )
        
    if args.dataset in ['FHC', 'all']:
        run_fhc_single_split_experiment(FHC_data, output_dir=FINAL_OUTPUT_DIR)
    
    print("所有指定的实验已完成！")
