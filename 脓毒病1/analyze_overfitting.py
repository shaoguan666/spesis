"""
分析模型过拟合情况
比较训练集和测试集的性能差异
"""

import pandas as pd
import numpy as np

# 读取结果
results_file = 'Outputs/svm_rf_results/svm_rf_results.csv'
df = pd.read_csv(results_file)

print("="*100)
print("模型过拟合分析报告")
print("="*100)

print("\n训练集 vs 测试集准确率对比:")
print("-"*100)
print(f"{'数据集':<15} {'模型':<15} {'训练集准确率':<15} {'测试集准确率':<15} {'差异':<15} {'过拟合程度':<15}")
print("-"*100)

for idx, row in df.iterrows():
    dataset = row['dataset']
    model = row['model']
    train_acc = row['train_acc'] * 100
    test_acc = row['test_acc'] * 100
    diff = train_acc - test_acc

    # 判断过拟合程度
    if diff < 5:
        overfitting_level = "无过拟合"
    elif diff < 10:
        overfitting_level = "轻微过拟合"
    elif diff < 20:
        overfitting_level = "中度过拟合"
    else:
        overfitting_level = "严重过拟合"

    print(f"{dataset:<15} {model:<15} {train_acc:>13.2f}% {test_acc:>13.2f}% {diff:>13.2f}% {overfitting_level:<15}")

print("\n"+"="*100)
print("详细性能指标对比 (测试集)")
print("="*100)

print(f"\n{'数据集':<15} {'模型':<15} {'准确率':<10} {'PPV':<10} {'NPV':<10} {'敏感度':<10} {'特异度':<10} {'F1':<10}")
print("-"*100)

for idx, row in df.iterrows():
    dataset = row['dataset']
    model = row['model']
    test_acc = row['test_acc'] * 100
    ppv = row['ppv'] * 100
    npv = row['npv'] * 100
    sensitivity = row['sensitivity'] * 100
    specificity = row['specificity'] * 100
    f1 = row['f1'] * 100

    print(f"{dataset:<15} {model:<15} {test_acc:>8.2f}% {ppv:>8.2f}% {npv:>8.2f}% {sensitivity:>8.2f}% {specificity:>8.2f}% {f1:>8.2f}%")

# 按模型分组统计
print("\n"+"="*100)
print("按模型统计的过拟合程度")
print("="*100)

for model in df['model'].unique():
    model_df = df[df['model'] == model]
    avg_train = model_df['train_acc'].mean() * 100
    avg_test = model_df['test_acc'].mean() * 100
    avg_diff = avg_train - avg_test

    print(f"\n【{model}】")
    print(f"  平均训练集准确率: {avg_train:.2f}%")
    print(f"  平均测试集准确率: {avg_test:.2f}%")
    print(f"  平均差异: {avg_diff:.2f}%")

    if avg_diff < 5:
        print(f"  评估: 泛化能力优秀,无过拟合问题")
    elif avg_diff < 10:
        print(f"  评估: 泛化能力良好,轻微过拟合")
    elif avg_diff < 20:
        print(f"  评估: 存在中度过拟合,建议调整正则化参数")
    else:
        print(f"  评估: 严重过拟合,需要增强正则化或减少模型复杂度")

# 混淆矩阵分析
print("\n"+"="*100)
print("混淆矩阵分析 (测试集)")
print("="*100)

for idx, row in df.iterrows():
    dataset = row['dataset']
    model = row['model']
    tn = row['tn']
    fp = row['fp']
    fn = row['fn']
    tp = row['tp']

    print(f"\n【{dataset} - {model}】")
    print(f"  真阴性(TN): {tn:>4}  |  假阳性(FP): {fp:>4}")
    print(f"  假阴性(FN): {fn:>4}  |  真阳性(TP): {tp:>4}")

    total = tn + fp + fn + tp
    print(f"  总样本数: {total}")
    print(f"  预测为正类: {tp + fp} (实际正类: {tp + fn})")
    print(f"  预测为负类: {tn + fn} (实际负类: {tn + fp})")

print("\n"+"="*100)
print("结论与建议")
print("="*100)

# Random Forest 分析
rf_df = df[df['model'] == 'RandomForest']
rf_train_avg = rf_df['train_acc'].mean() * 100
rf_test_avg = rf_df['test_acc'].mean() * 100
rf_diff_avg = rf_train_avg - rf_test_avg

print(f"\n【Random Forest】")
print(f"  训练集平均准确率: {rf_train_avg:.2f}%")
print(f"  测试集平均准确率: {rf_test_avg:.2f}%")
print(f"  过拟合程度: {rf_diff_avg:.2f}%")

if rf_diff_avg > 15:
    print("\n  建议:")
    print("  1. 减少树的数量 (n_estimators)")
    print("  2. 减少树的最大深度 (max_depth)")
    print("  3. 增加叶节点最小样本数 (min_samples_leaf)")
    print("  4. 增加分裂所需最小样本数 (min_samples_split)")
    print("  5. 使用更强的正则化 (降低max_features)")
else:
    print("\n  [OK] 泛化能力良好")

# SVM 分析
svm_df = df[df['model'] == 'SVM']
svm_train_avg = svm_df['train_acc'].mean() * 100
svm_test_avg = svm_df['test_acc'].mean() * 100
svm_diff_avg = svm_train_avg - svm_test_avg

print(f"\n【SVM】")
print(f"  训练集平均准确率: {svm_train_avg:.2f}%")
print(f"  测试集平均准确率: {svm_test_avg:.2f}%")
print(f"  过拟合程度: {svm_diff_avg:.2f}%")

if svm_diff_avg > 10:
    print("\n  建议:")
    print("  1. 增加正则化参数 C (减小C值)")
    print("  2. 调整核函数参数 gamma")
    print("  3. 尝试不同的核函数")
else:
    print("\n  [OK] 泛化能力良好")

print("\n"+"="*100)
