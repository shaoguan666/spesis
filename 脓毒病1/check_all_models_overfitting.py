"""
检查所有模型的过拟合情况
包括: XGBoost, Random Forest, SVM, PyTorch End2End
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# 配置
DATASET_NAMES = ['PhysioNet_A', 'PhysioNet_B', 'FHC']
DATA_DIR = 'Outputs/final_res'

def load_data(dataset_name):
    """加载训练集和测试集"""
    train_path = os.path.join(DATA_DIR, f'{dataset_name}_train_set.csv')
    test_path = os.path.join(DATA_DIR, f'{dataset_name}_test_set.csv')

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    X_train_df = train_df.drop('SepsisLabel', axis=1)
    y_train = train_df['SepsisLabel'].values
    X_test_df = test_df.drop('SepsisLabel', axis=1)
    y_test = test_df['SepsisLabel'].values

    return X_train_df, y_train, X_test_df, y_test

def evaluate_model(y_true, y_pred, model_name, dataset_name, split_type):
    """评估模型性能"""
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    else:
        ppv = npv = sensitivity = specificity = 0
        tn = fp = fn = tp = 0

    return {
        'model': model_name,
        'dataset': dataset_name,
        'split': split_type,
        'accuracy': acc * 100,
        'ppv': ppv * 100,
        'npv': npv * 100,
        'sensitivity': sensitivity * 100,
        'specificity': specificity * 100,
        'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp
    }

print("="*100)
print("所有模型过拟合分析")
print("="*100)

all_results = []

# 遍历所有数据集
for dataset_name in DATASET_NAMES:
    print(f"\n{'='*100}")
    print(f"数据集: {dataset_name}")
    print(f"{'='*100}")

    # 加载数据
    X_train_df, y_train, X_test_df, y_test = load_data(dataset_name)

    # 零值填充
    X_train = X_train_df.fillna(0).values
    X_test = X_test_df.fillna(0).values

    # 标准化 (用于SVM和PyTorch)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # ========== 1. XGBoost ==========
    xgb_model_path = os.path.join(DATA_DIR, f'{dataset_name}_model.pkl')
    if os.path.exists(xgb_model_path):
        print(f"\n检查 XGBoost 模型...")
        with open(xgb_model_path, 'rb') as f:
            xgb_model = pickle.load(f)

        # 确保特征列一致
        if hasattr(xgb_model, 'feature_names_in_'):
            X_train_xgb = X_train_df[xgb_model.feature_names_in_].fillna(0).values
            X_test_xgb = X_test_df[xgb_model.feature_names_in_].fillna(0).values
        else:
            X_train_xgb = X_train
            X_test_xgb = X_test

        # 预测
        y_train_pred = xgb_model.predict(X_train_xgb)
        y_test_pred = xgb_model.predict(X_test_xgb)

        # 评估
        train_result = evaluate_model(y_train, y_train_pred, 'XGBoost', dataset_name, 'train')
        test_result = evaluate_model(y_test, y_test_pred, 'XGBoost', dataset_name, 'test')

        all_results.append(train_result)
        all_results.append(test_result)

        print(f"  训练集准确率: {train_result['accuracy']:.2f}%")
        print(f"  测试集准确率: {test_result['accuracy']:.2f}%")
        print(f"  差异: {train_result['accuracy'] - test_result['accuracy']:.2f}%")

    # ========== 2. Random Forest ==========
    rf_model_path = f'Outputs/svm_rf_models/{dataset_name}_rf_model.pkl'
    if os.path.exists(rf_model_path):
        print(f"\n检查 Random Forest 模型...")
        with open(rf_model_path, 'rb') as f:
            rf_model = pickle.load(f)

        # 预测
        y_train_pred = rf_model.predict(X_train)
        y_test_pred = rf_model.predict(X_test)

        # 评估
        train_result = evaluate_model(y_train, y_train_pred, 'RandomForest', dataset_name, 'train')
        test_result = evaluate_model(y_test, y_test_pred, 'RandomForest', dataset_name, 'test')

        all_results.append(train_result)
        all_results.append(test_result)

        print(f"  训练集准确率: {train_result['accuracy']:.2f}%")
        print(f"  测试集准确率: {test_result['accuracy']:.2f}%")
        print(f"  差异: {train_result['accuracy'] - test_result['accuracy']:.2f}%")

    # ========== 3. SVM ==========
    svm_model_path = f'Outputs/svm_rf_models/{dataset_name}_svm_model.pkl'
    if os.path.exists(svm_model_path):
        print(f"\n检查 SVM 模型...")
        with open(svm_model_path, 'rb') as f:
            svm_data = pickle.load(f)
            svm_model = svm_data['model']
            # svm_scaler = svm_data['scaler']  # SVM有自己的scaler

        # 预测 (使用标准化数据)
        y_train_pred = svm_model.predict(X_train_scaled)
        y_test_pred = svm_model.predict(X_test_scaled)

        # 评估
        train_result = evaluate_model(y_train, y_train_pred, 'SVM', dataset_name, 'train')
        test_result = evaluate_model(y_test, y_test_pred, 'SVM', dataset_name, 'test')

        all_results.append(train_result)
        all_results.append(test_result)

        print(f"  训练集准确率: {train_result['accuracy']:.2f}%")
        print(f"  测试集准确率: {test_result['accuracy']:.2f}%")
        print(f"  差异: {train_result['accuracy'] - test_result['accuracy']:.2f}%")

    # ========== 4. PyTorch End2End ==========
    pytorch_model_path = os.path.join(DATA_DIR, f'{dataset_name}_pytorch_end2end_model.pth')
    if os.path.exists(pytorch_model_path):
        print(f"\n检查 PyTorch End2End 模型...")

        # 导入PyTorch模型类
        import sys
        sys.path.append(os.path.dirname(__file__))
        from final_end2_train import EnhancedTorchClassifierWrapper

        # 加载模型
        pytorch_model = EnhancedTorchClassifierWrapper.load_model(pytorch_model_path)

        # 需要重新标准化数据(PyTorch有自己的预处理)
        imputer = SimpleImputer(strategy='median')
        X_train_imputed = imputer.fit_transform(X_train_df)
        X_test_imputed = imputer.transform(X_test_df)

        scaler_pt = StandardScaler()
        X_train_scaled_pt = scaler_pt.fit_transform(X_train_imputed)
        X_test_scaled_pt = scaler_pt.transform(X_test_imputed)

        # 预测
        y_train_pred = pytorch_model.predict(X_train_scaled_pt)
        y_test_pred = pytorch_model.predict(X_test_scaled_pt)

        # 评估
        train_result = evaluate_model(y_train, y_train_pred, 'PyTorch_End2End', dataset_name, 'train')
        test_result = evaluate_model(y_test, y_test_pred, 'PyTorch_End2End', dataset_name, 'test')

        all_results.append(train_result)
        all_results.append(test_result)

        print(f"  训练集准确率: {train_result['accuracy']:.2f}%")
        print(f"  测试集准确率: {test_result['accuracy']:.2f}%")
        print(f"  差异: {train_result['accuracy'] - test_result['accuracy']:.2f}%")

# 汇总结果
print("\n\n" + "="*120)
print("汇总结果 - 训练集 vs 测试集对比")
print("="*120)

results_df = pd.DataFrame(all_results)

# 重塑数据以便对比
train_df = results_df[results_df['split'] == 'train'].copy()
test_df = results_df[results_df['split'] == 'test'].copy()

train_df = train_df.rename(columns={'accuracy': 'train_acc'})
test_df = test_df.rename(columns={'accuracy': 'test_acc'})

# 合并
comparison_df = pd.merge(
    train_df[['model', 'dataset', 'train_acc']],
    test_df[['model', 'dataset', 'test_acc']],
    on=['model', 'dataset']
)

comparison_df['overfitting'] = comparison_df['train_acc'] - comparison_df['test_acc']

# 添加过拟合评估
def assess_overfitting(diff):
    if diff < 5:
        return "无过拟合"
    elif diff < 10:
        return "轻微"
    elif diff < 20:
        return "中度"
    else:
        return "严重"

comparison_df['评估'] = comparison_df['overfitting'].apply(assess_overfitting)

print("\n完整对比表:")
print(comparison_df.to_string(index=False))

# 按模型分组统计
print("\n" + "="*120)
print("按模型统计")
print("="*120)

for model in comparison_df['model'].unique():
    model_data = comparison_df[comparison_df['model'] == model]
    avg_train = model_data['train_acc'].mean()
    avg_test = model_data['test_acc'].mean()
    avg_diff = model_data['overfitting'].mean()

    print(f"\n【{model}】")
    print(f"  平均训练集准确率: {avg_train:.2f}%")
    print(f"  平均测试集准确率: {avg_test:.2f}%")
    print(f"  平均过拟合程度: {avg_diff:.2f}%")
    print(f"  评估: {assess_overfitting(avg_diff)}")

# 保存结果
output_file = 'Outputs/all_models_overfitting_analysis.csv'
os.makedirs('Outputs', exist_ok=True)
comparison_df.to_csv(output_file, index=False)
print(f"\n结果已保存到: {output_file}")

# 保存详细结果
detailed_file = 'Outputs/all_models_detailed_results.csv'
results_df.to_csv(detailed_file, index=False)
print(f"详细结果已保存到: {detailed_file}")

print("\n" + "="*120)
