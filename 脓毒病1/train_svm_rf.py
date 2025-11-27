"""
使用SVM和Random Forest在final_res数据上训练模型
输入: Outputs/final_res/*_train_set.csv 和 *_test_set.csv
输出: 训练好的模型和性能评估
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# ==================== 配置 ====================
INPUT_DIR = 'Outputs/final_res'
OUTPUT_DIR = 'Outputs/svm_rf_models'
RESULTS_DIR = 'Outputs/svm_rf_results'
DATASET_NAMES = ['PhysioNet_A', 'PhysioNet_B', 'FHC']

# ==================== 数据加载和预处理 ====================
def load_and_preprocess_data(dataset_name, data_dir=INPUT_DIR):
    """加载并预处理数据"""
    print(f"\n正在加载 {dataset_name} 数据集...")

    train_path = os.path.join(data_dir, f'{dataset_name}_train_set.csv')
    test_path = os.path.join(data_dir, f'{dataset_name}_test_set.csv')

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"找不到数据文件: {dataset_name}")

    # 读取数据
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # 分离特征和标签
    X_train_df = train_df.drop('SepsisLabel', axis=1)
    y_train = train_df['SepsisLabel'].values
    X_test_df = test_df.drop('SepsisLabel', axis=1)
    y_test = test_df['SepsisLabel'].values

    print(f"   训练集: {X_train_df.shape}, 测试集: {X_test_df.shape}")
    print(f"   类别分布 - 训练集: {np.bincount(y_train)}, 测试集: {np.bincount(y_test)}")

    return X_train_df, y_train, X_test_df, y_test

# ==================== 模型训练和评估 ====================
def train_and_evaluate_model(model, model_name, X_train, y_train, X_test, y_test, dataset_name):
    """训练模型并评估"""
    print(f"\n正在训练 {model_name} 模型...")

    # 训练模型
    model.fit(X_train, y_train)

    # 预测
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)

    # 预测概率（用于AUC计算）
    if hasattr(model, 'predict_proba'):
        y_proba_test = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, 'decision_function'):
        y_proba_test = model.decision_function(X_test)
    else:
        y_proba_test = None

    # 计算指标
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)

    train_cm = confusion_matrix(y_train, y_pred_train)
    test_cm = confusion_matrix(y_test, y_pred_test)

    # 详细指标
    if test_cm.shape == (2, 2):
        tn, fp, fn, tp = test_cm.ravel()

        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

        # 计算AUC
        auc = roc_auc_score(y_test, y_proba_test) if y_proba_test is not None else 0

        print(f"\n{'='*60}")
        print(f"{model_name} 在 {dataset_name} 上的结果")
        print(f"{'='*60}")
        print(f"训练集准确率: {train_acc:.4f}")
        print(f"测试集准确率: {test_acc:.4f}")
        print(f"\n混淆矩阵 (测试集):")
        print(f"   TN={tn}, FP={fp}")
        print(f"   FN={fn}, TP={tp}")
        print(f"\n详细指标:")
        print(f"   PPV (精确率):    {ppv*100:.2f}%")
        print(f"   NPV (阴性预测值): {npv*100:.2f}%")
        print(f"   敏感度 (召回率):  {sensitivity*100:.2f}%")
        print(f"   特异度:          {specificity*100:.2f}%")
        print(f"   F1-Score:       {f1*100:.2f}%")
        print(f"   AUC:            {auc:.4f}")
        print(f"{'='*60}\n")

        return {
            'dataset': dataset_name,
            'model': model_name,
            'train_acc': train_acc,
            'test_acc': test_acc,
            'ppv': ppv,
            'npv': npv,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'f1': f1,
            'auc': auc,
            'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
        }

    return None

# ==================== 主函数 ====================
def main():
    print("="*60)
    print("使用SVM和Random Forest训练脓毒病预测模型")
    print("="*60)

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = []

    # 遍历所有数据集
    for dataset_name in DATASET_NAMES:
        try:
            # 1. 加载数据
            X_train_df, y_train, X_test_df, y_test = load_and_preprocess_data(dataset_name)

            # 2. 缺失值处理 - 使用零值填充
            print(f"   正在处理缺失值...")
            X_train = X_train_df.fillna(0).values
            X_test = X_test_df.fillna(0).values

            # 3. 数据标准化 (对SVM很重要)
            print(f"   正在标准化数据...")
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            # ==================== SVM ====================
            print(f"\n{'='*60}")
            print(f"训练 SVM 模型 - {dataset_name}")
            print(f"{'='*60}")

            # SVM配置 - 针对不平衡数据集
            svm_model = SVC(
                kernel='rbf',           # RBF核
                C=1.0,                  # 正则化参数
                gamma='scale',          # 核系数
                class_weight='balanced', # 自动平衡类别权重
                probability=True,       # 启用概率预测
                random_state=42,
                max_iter=1000
            )

            # 训练和评估SVM (使用标准化数据)
            svm_result = train_and_evaluate_model(
                svm_model, 'SVM',
                X_train_scaled, y_train,
                X_test_scaled, y_test,
                dataset_name
            )
            if svm_result:
                all_results.append(svm_result)

            # 保存SVM模型
            svm_model_path = os.path.join(OUTPUT_DIR, f'{dataset_name}_svm_model.pkl')
            with open(svm_model_path, 'wb') as f:
                pickle.dump({'model': svm_model, 'scaler': scaler}, f)
            print(f"SVM模型已保存: {svm_model_path}")

            # ==================== Random Forest ====================
            print(f"\n{'='*60}")
            print(f"训练 Random Forest 模型 - {dataset_name}")
            print(f"{'='*60}")

            # Random Forest配置
            rf_model = RandomForestClassifier(
                n_estimators=200,       # 树的数量
                max_depth=20,           # 最大深度
                min_samples_split=5,    # 分裂所需的最小样本数
                min_samples_leaf=2,     # 叶节点最小样本数
                max_features='sqrt',    # 每次分裂考虑的特征数
                class_weight='balanced', # 自动平衡类别权重
                random_state=42,
                n_jobs=-1               # 使用所有CPU核心
            )

            # 训练和评估RF (使用未标准化数据，RF对尺度不敏感)
            rf_result = train_and_evaluate_model(
                rf_model, 'RandomForest',
                X_train, y_train,
                X_test, y_test,
                dataset_name
            )
            if rf_result:
                all_results.append(rf_result)

            # 保存RF模型
            rf_model_path = os.path.join(OUTPUT_DIR, f'{dataset_name}_rf_model.pkl')
            with open(rf_model_path, 'wb') as f:
                pickle.dump(rf_model, f)
            print(f"Random Forest模型已保存: {rf_model_path}")

        except Exception as e:
            print(f"\n处理 {dataset_name} 时出错: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # ==================== 结果汇总 ====================
    if all_results:
        print("\n" + "="*60)
        print("所有结果汇总")
        print("="*60)

        results_df = pd.DataFrame(all_results)
        print(results_df[['dataset', 'model', 'test_acc', 'ppv', 'npv',
                         'sensitivity', 'specificity', 'f1', 'auc']].to_string(index=False))

        # 保存结果
        results_path = os.path.join(RESULTS_DIR, 'svm_rf_results.csv')
        results_df.to_csv(results_path, index=False)
        print(f"\n结果已保存到: {results_path}")

        # 按模型分组统计平均性能
        print("\n" + "="*60)
        print("各模型平均性能对比")
        print("="*60)
        avg_by_model = results_df.groupby('model')[
            ['test_acc', 'ppv', 'npv', 'sensitivity', 'specificity', 'f1', 'auc']
        ].mean()
        print(avg_by_model.to_string())

        # 按数据集分组统计
        print("\n" + "="*60)
        print("各数据集上的性能对比")
        print("="*60)
        avg_by_dataset = results_df.groupby('dataset')[
            ['test_acc', 'ppv', 'npv', 'sensitivity', 'specificity', 'f1', 'auc']
        ].mean()
        print(avg_by_dataset.to_string())

    print("\n" + "="*60)
    print("训练完成!")
    print("="*60)
    print(f"模型保存位置: {OUTPUT_DIR}")
    print(f"结果保存位置: {RESULTS_DIR}")

if __name__ == "__main__":
    main()
