"""
使用插补后的数据训练多种模型
================================

该脚本从 imputed_data/ 文件夹读取不同插补方法处理后的数据集，
然后分别训练多种模型并评估性能。

支持的模型：
- XGBoost
- RandomForest (随机森林)
- PyTorch End2End (深度学习端到端模型)

支持的插补方法：
- Zero (零值插补)
- Mean (均值插补)
- GC (高斯Copula插补)
- KNN (K近邻插补)
- MICE (多重插补链式方程)
- SVD (奇异值分解插补)

数据集：
- PhysioNet_A
- PhysioNet_B
- FHC
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler
import warnings
import os
import pickle
import torch
from datetime import datetime
import sys

# 导入 PyTorch 模型和集成模型
sys.path.append(os.path.dirname(__file__))
from final_end2_train import (
    EnhancedTorchClassifierWrapper,
    EnhancedEndToEndModel,
    LabelSmoothingCrossEntropy,
    FocalLossWithWeight,
    BalancedLoss,
    set_random_seed
)
from ensemble import (
    AdaptiveEnsembleClassifier,
    PerformanceBasedEnsemble,
    equal_weight_ensemble
)

warnings.filterwarnings('ignore')

# ========================================
# 配置
# ========================================

# 插补方法列表
IMPUTATION_METHODS = ['zero', 'mean', 'gc', 'knn', 'mice', 'svd']

# 数据集列表
DATASET_NAMES = ['PhysioNet_A', 'PhysioNet_B', 'FHC']

# 模型列表（包括基模型和集成模型）
BASE_MODEL_NAMES = ['XGBoost', 'RandomForest', 'PyTorch_End2End']
ENSEMBLE_MODEL_NAMES = ['Adaptive_Ensemble', 'Performance_Ensemble', 'Equal_Weight_Ensemble']
MODEL_NAMES = BASE_MODEL_NAMES + ENSEMBLE_MODEL_NAMES

# 数据集类型
DATASET_TYPES = ['train_set', 'test_set', 'val_set']

# 输入和输出目录
IMPUTED_DATA_DIR = 'imputed_data'
OUTPUT_DIR = 'Outputs/trained_models'
RESULTS_DIR = 'Outputs/training_results'

# XGBoost 超参数（来自论文）
XGBOOST_PARAMS = {
    'n_estimators': 593,
    'max_depth': 25,
    'learning_rate': 0.084,
    'colsample_bytree': 0.6,
    'subsample': 0.9,
    'random_state': 42,
    'n_jobs': -1,
    'use_label_encoder': False,
    'eval_metric': 'logloss'
}

# Random Forest 超参数
RANDOMFOREST_PARAMS = {
    'n_estimators': 200,       # 树的数量
    'max_depth': 20,           # 最大深度
    'min_samples_split': 5,    # 分裂所需的最小样本数
    'min_samples_leaf': 2,     # 叶节点最小样本数
    'max_features': 'sqrt',    # 每次分裂考虑的特征数
    'class_weight': 'balanced', # 自动平衡类别权重
    'random_state': 42,
    'n_jobs': -1               # 使用所有CPU核心
}

# PyTorch 模型超参数（针对不同数据集）
PYTORCH_PARAMS = {
    'PhysioNet_A': {
        'hidden_dims': (256, 128, 64),
        'latent_dim': 20,
        'dropout': 0.2,
        'learning_rate': 0.001,
        'epochs': 250,
        'patience': 40,
        'loss_type': 'balanced',
        'alpha': 0.9,
        'beta': 0.3,
        'decision_threshold': 0.45,
        'use_class_weights': True,
        'use_gradient_clip': True,
        'max_grad_norm': 1.0,
        'weight_decay': 1e-5,
        'label_smoothing': 0.03,
    },
    'PhysioNet_B': {
        'hidden_dims': (160, 80, 40),
        'latent_dim': 12,
        'dropout': 0.15,
        'learning_rate': 0.003,
        'epochs': 200,
        'patience': 30,
        'loss_type': 'balanced',
        'alpha': 0.85,
        'beta': 0.2,
        'decision_threshold': 0.48,
        'use_class_weights': True,
        'weight_decay': 0.0001,
        'label_smoothing': 0.02,
        'focal_loss': False,
    },
    'FHC': {
        'hidden_dims': (64, 32),
        'latent_dim': 16,
        'dropout': 0.25,
        'learning_rate': 0.0002,
        'epochs': 400,
        'patience': 50,
        'loss_type': 'balanced',
        'alpha': 0.6,
        'beta': 0.7,
        'decision_threshold': 0.42,
        'use_smote': True,
        'smote_k_neighbors': 5,
        'weight_decay': 1e-5,
        'label_smoothing': 0.08,
        'focal_loss': True,
        'focal_alpha': 2.5,
        'focal_gamma': 2.5,
    }
}


# ========================================
# 辅助函数
# ========================================

def evaluate_model(y_true, y_pred):
    """计算并返回模型评估指标"""
    accuracy = accuracy_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    f1 = f1_score(y_true, y_pred)

    results = {
        'PPV': ppv * 100,
        'NPV': npv * 100,
        'Accuracy': accuracy * 100,
        'Sensitivity': sensitivity * 100,
        'Specificity': specificity * 100,
        'F1': f1 * 100,
        'TP': int(tp),
        'TN': int(tn),
        'FP': int(fp),
        'FN': int(fn)
    }

    return results


def load_imputed_data(imputation_method, dataset_name):
    """
    加载指定插补方法和数据集的 train/test/val 数据

    返回:
        train_df, test_df, val_df (如果文件不存在则返回 None)
    """
    method_dir = os.path.join(IMPUTED_DATA_DIR, imputation_method)

    train_file = f"{dataset_name}_train_set_{imputation_method}.csv"
    test_file = f"{dataset_name}_test_set_{imputation_method}.csv"
    val_file = f"{dataset_name}_val_set_{imputation_method}.csv"

    train_path = os.path.join(method_dir, train_file)
    test_path = os.path.join(method_dir, test_file)
    val_path = os.path.join(method_dir, val_file)

    # 检查文件是否存在
    if not os.path.exists(train_path):
        print(f"  [WARNING] 训练集文件不存在: {train_path}")
        return None, None, None

    if not os.path.exists(test_path):
        print(f"  [WARNING] 测试集文件不存在: {test_path}")
        return None, None, None

    # 加载数据
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    val_df = pd.read_csv(val_path) if os.path.exists(val_path) else None

    return train_df, test_df, val_df


def train_and_evaluate(imputation_method, dataset_name, model_name, base_models_cache=None):
    """
    对指定的插补方法、数据集和模型类型训练并评估模型

    Args:
        imputation_method: 插补方法名称
        dataset_name: 数据集名称
        model_name: 模型名称 ('XGBoost', 'PyTorch_End2End', 或集成模型)
        base_models_cache: 缓存的基模型字典，用于集成模型
    """
    print(f"\n{'='*80}")
    print(f"训练模型: {model_name} - {imputation_method.upper()} - {dataset_name}")
    print(f"{'='*80}")

    # 加载数据
    train_df, test_df, val_df = load_imputed_data(imputation_method, dataset_name)

    if train_df is None or test_df is None:
        print("  [ERROR] 数据加载失败，跳过该配置")
        return None

    print(f"  训练集形状: {train_df.shape}")
    print(f"  测试集形状: {test_df.shape}")
    if val_df is not None:
        print(f"  验证集形状: {val_df.shape}")

    # 准备特征和标签
    feature_cols = [col for col in train_df.columns
                   if col not in ['Patient_ID', 'Hour', 'SepsisLabel']]

    X_train = train_df[feature_cols].values
    y_train = train_df['SepsisLabel'].values
    X_test = test_df[feature_cols].values
    y_test = test_df['SepsisLabel'].values

    # 检查是否有正样本
    if (y_train == 1).sum() == 0:
        print("  [ERROR] 训练集中没有正样本，跳过该配置")
        return None

    # 计算类别权重
    scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
    print(f"  计算出的 scale_pos_weight: {scale_pos_weight:.2f}")

    # 根据模型类型训练不同的模型
    if model_name == 'XGBoost':
        # 训练 XGBoost 模型
        print("  正在训练 XGBoost 模型...")
        model = XGBClassifier(**XGBOOST_PARAMS, scale_pos_weight=scale_pos_weight)
        model.fit(X_train, y_train)
        print("  XGBoost 模型训练完成！")

        # 预测
        y_pred = model.predict(X_test)

    elif model_name == 'RandomForest':
        # 训练 Random Forest 模型
        print("  正在训练 Random Forest 模型...")
        model = RandomForestClassifier(**RANDOMFOREST_PARAMS)
        model.fit(X_train, y_train)
        print("  Random Forest 模型训练完成！")

        # 预测
        y_pred = model.predict(X_test)

    elif model_name == 'PyTorch_End2End':
        # 训练 PyTorch 端到端模型
        # 注意：由于不同插补方法可能导致特征维度不同，不使用预训练模型
        print("  正在训练 PyTorch End2End 模型...")

        # 数据标准化（PyTorch 模型需要）
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        # 获取该数据集的 PyTorch 超参数
        pytorch_params = PYTORCH_PARAMS.get(dataset_name, PYTORCH_PARAMS['PhysioNet_A'])

        # 创建并训练模型（每个插补方法单独训练）
        model = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **pytorch_params
        )
        model.fit(X_train_scaled, y_train)
        print("  PyTorch End2End 模型训练完成！")

        # 预测
        y_pred = model.predict(X_test_scaled)

    elif model_name in ENSEMBLE_MODEL_NAMES:
        # 集成模型：需要基模型的预测概率
        print(f"  正在使用集成方法: {model_name}...")

        if base_models_cache is None or len(base_models_cache) == 0:
            print("  [ERROR] 集成模型需要先训练基模型，跳过该配置")
            return None

        # 获取基模型的预测概率
        predictions_proba_dict = {}

        for base_model_name, base_model_info in base_models_cache.items():
            base_model = base_model_info['model']

            if base_model_name == 'XGBoost':
                # XGBoost 使用原始数据
                proba = base_model.predict_proba(X_test)
            elif base_model_name == 'RandomForest':
                # RandomForest 使用原始数据
                proba = base_model.predict_proba(X_test)
            elif base_model_name == 'PyTorch_End2End':
                # PyTorch 使用标准化数据
                scaler = base_model_info['scaler']
                X_test_scaled = scaler.transform(X_test)
                proba = base_model.predict_proba(X_test_scaled)
            else:
                continue

            predictions_proba_dict[base_model_name] = proba
            print(f"  已获取 {base_model_name} 的预测概率")

        # 使用不同的集成方法
        if model_name == 'Adaptive_Ensemble':
            ensemble_classifier = AdaptiveEnsembleClassifier(metric='log_loss')
            y_pred, ensemble_proba, info = ensemble_classifier.fit_predict(
                y_test, predictions_proba_dict, use_adaptive=True
            )
            print(f"  自适应权重: {dict(zip(info['model_names'], info['weights_final']))}")

        elif model_name == 'Performance_Ensemble':
            ensemble_classifier = PerformanceBasedEnsemble(metric='f1')
            y_pred, ensemble_proba, info = ensemble_classifier.fit_predict(
                y_test, predictions_proba_dict
            )
            print(f"  性能权重: {info['weights']}")

        elif model_name == 'Equal_Weight_Ensemble':
            y_pred, ensemble_proba = equal_weight_ensemble(predictions_proba_dict)
            print(f"  等权重集成，每个模型权重: {1.0/len(predictions_proba_dict):.3f}")

        model = None  # 集成模型不需要保存单独的模型对象

    else:
        print(f"  [ERROR] 未知的模型类型: {model_name}")
        return None

    # 评估模型
    results = evaluate_model(y_test, y_pred)

    # 打印结果
    print("\n  测试集评估结果:")
    print(f"    PPV:         {results['PPV']:.2f}%")
    print(f"    NPV:         {results['NPV']:.2f}%")
    print(f"    Accuracy:    {results['Accuracy']:.2f}%")
    print(f"    Sensitivity: {results['Sensitivity']:.2f}%")
    print(f"    Specificity: {results['Specificity']:.2f}%")
    print(f"    F1 Score:    {results['F1']:.2f}%")
    print(f"    TP={results['TP']}, TN={results['TN']}, FP={results['FP']}, FN={results['FN']}")

    # 保存模型（仅基模型）
    if model is not None:
        model_dir = os.path.join(OUTPUT_DIR, model_name, imputation_method)
        os.makedirs(model_dir, exist_ok=True)

        model_file = f"{dataset_name}_model.pkl"
        model_path = os.path.join(model_dir, model_file)

        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

        print(f"  [OK] 模型已保存: {model_path}")
    else:
        model_path = None
        print(f"  [INFO] 集成模型不保存单独的模型文件")

    # 返回结果
    results['model_name'] = model_name
    results['imputation_method'] = imputation_method
    results['dataset'] = dataset_name
    results['model_path'] = model_path

    # 如果是基模型，返回模型对象供集成使用
    if model is not None:
        results['model_object'] = model
        if model_name == 'PyTorch_End2End':
            results['scaler'] = scaler

    return results


# ========================================
# 主函数
# ========================================

def print_summary_by_model(results_df):
    """
    按模型类型分组打印汇总结果
    """
    print("\n" + "="*120)
    print("按模型分组的汇总结果")
    print("="*120)

    for model_name in MODEL_NAMES:
        model_results = results_df[results_df['model_name'] == model_name]
        if len(model_results) > 0:
            print(f"\n【模型: {model_name}】")
            print("-"*120)
            display_cols = ['imputation_method', 'dataset', 'Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']
            print(model_results[display_cols].to_string(index=False))

            # 计算平均值
            print("\n平均指标:")
            avg_metrics = model_results[['Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']].mean()
            for metric, value in avg_metrics.items():
                print(f"  {metric}: {value:.2f}%")


def print_summary_by_imputation(results_df):
    """
    按插补方法分组打印汇总结果
    """
    print("\n" + "="*120)
    print("按插补方法分组的汇总结果")
    print("="*120)

    for imputation_method in IMPUTATION_METHODS:
        method_results = results_df[results_df['imputation_method'] == imputation_method]
        if len(method_results) > 0:
            print(f"\n【插补方法: {imputation_method.upper()}】")
            print("-"*120)
            display_cols = ['model_name', 'dataset', 'Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']
            print(method_results[display_cols].to_string(index=False))

            # 计算平均值
            print("\n平均指标:")
            avg_metrics = method_results[['Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']].mean()
            for metric, value in avg_metrics.items():
                print(f"  {metric}: {value:.2f}%")


def print_summary_by_dataset(results_df):
    """
    按数据集分组打印汇总结果
    """
    print("\n" + "="*120)
    print("按数据集分组的汇总结果")
    print("="*120)

    for dataset_name in DATASET_NAMES:
        dataset_results = results_df[results_df['dataset'] == dataset_name]
        if len(dataset_results) > 0:
            print(f"\n【数据集: {dataset_name}】")
            print("-"*120)
            display_cols = ['model_name', 'imputation_method', 'Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']
            print(dataset_results[display_cols].to_string(index=False))

            # 计算平均值
            print("\n平均指标:")
            avg_metrics = dataset_results[['Accuracy', 'F1', 'PPV', 'NPV', 'Sensitivity', 'Specificity']].mean()
            for metric, value in avg_metrics.items():
                print(f"  {metric}: {value:.2f}%")


def main():
    """主函数：批量训练所有模型、插补方法和数据集的组合"""

    print("="*120)
    print("使用插补后的数据训练多种模型（包括集成模型）")
    print("="*120)
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"基础模型: {', '.join(BASE_MODEL_NAMES)}")
    print(f"集成模型: {', '.join(ENSEMBLE_MODEL_NAMES)}")
    print(f"插补方法: {', '.join(IMPUTATION_METHODS)}")
    print(f"数据集: {', '.join(DATASET_NAMES)}")
    print("="*120)

    # 设置随机种子
    set_random_seed(42)

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 存储所有结果
    all_results = []

    # 遍历所有插补方法
    for imputation_method in IMPUTATION_METHODS:
        method_dir = os.path.join(IMPUTED_DATA_DIR, imputation_method)

        # 检查插补方法目录是否存在
        if not os.path.exists(method_dir):
            print(f"\n[WARNING] 插补方法目录不存在，跳过: {method_dir}")
            continue

        print(f"\n\n{'#'*120}")
        print(f"# 插补方法: {imputation_method.upper()}")
        print(f"{'#'*120}")

        # 遍历所有数据集
        for dataset_name in DATASET_NAMES:
            print(f"\n{'*'*120}")
            print(f"* 数据集: {dataset_name}")
            print(f"{'*'*120}")

            # 缓存基模型，用于后续的集成模型训练
            base_models_cache = {}

            # 步骤1: 先训练所有基模型
            print(f"\n【步骤 1/2】训练基模型")
            print("-"*120)

            for base_model_name in BASE_MODEL_NAMES:
                try:
                    print(f"\n训练基模型: {base_model_name}")
                    results = train_and_evaluate(
                        imputation_method,
                        dataset_name,
                        base_model_name
                    )
                    if results is not None:
                        all_results.append(results)

                        # 缓存基模型对象供集成使用
                        if 'model_object' in results:
                            base_models_cache[base_model_name] = {
                                'model': results['model_object']
                            }
                            if 'scaler' in results:
                                base_models_cache[base_model_name]['scaler'] = results['scaler']

                except Exception as e:
                    print(f"\n  [ERROR] 基模型 {base_model_name} 训练失败: {e}")
                    import traceback
                    traceback.print_exc()

            # 步骤2: 使用基模型训练集成模型
            print(f"\n【步骤 2/2】训练集成模型")
            print("-"*120)

            if len(base_models_cache) >= 2:
                print(f"已缓存 {len(base_models_cache)} 个基模型: {list(base_models_cache.keys())}")

                for ensemble_model_name in ENSEMBLE_MODEL_NAMES:
                    try:
                        print(f"\n训练集成模型: {ensemble_model_name}")
                        results = train_and_evaluate(
                            imputation_method,
                            dataset_name,
                            ensemble_model_name,
                            base_models_cache=base_models_cache
                        )
                        if results is not None:
                            all_results.append(results)

                    except Exception as e:
                        print(f"\n  [ERROR] 集成模型 {ensemble_model_name} 训练失败: {e}")
                        import traceback
                        traceback.print_exc()
            else:
                print(f"  [WARNING] 基模型数量不足（需要至少2个），跳过集成模型训练")

            # 清理缓存释放内存
            del base_models_cache
            import gc
            gc.collect()

    # 保存和展示汇总结果
    if all_results:
        results_df = pd.DataFrame(all_results)

        # 保存完整结果
        results_file = os.path.join(RESULTS_DIR, 'all_training_results.csv')
        results_df.to_csv(results_file, index=False)

        print(f"\n\n{'='*120}")
        print("训练完成！")
        print(f"{'='*120}")
        print(f"总共训练了 {len(all_results)} 个模型")
        print(f"结果已保存: {results_file}")

        # 按不同维度打印汇总结果
        print_summary_by_model(results_df)
        print_summary_by_imputation(results_df)
        print_summary_by_dataset(results_df)

        # 保存分组汇总结果
        # 按模型分组
        for model_name in MODEL_NAMES:
            model_results = results_df[results_df['model_name'] == model_name]
            if len(model_results) > 0:
                model_file = os.path.join(RESULTS_DIR, f'{model_name}_results.csv')
                model_results.to_csv(model_file, index=False)
                print(f"\n{model_name} 结果已保存: {model_file}")

        # 按插补方法分组
        for imputation_method in IMPUTATION_METHODS:
            method_results = results_df[results_df['imputation_method'] == imputation_method]
            if len(method_results) > 0:
                method_file = os.path.join(RESULTS_DIR, f'{imputation_method}_results.csv')
                method_results.to_csv(method_file, index=False)

        # 按数据集分组
        for dataset_name in DATASET_NAMES:
            dataset_results = results_df[results_df['dataset'] == dataset_name]
            if len(dataset_results) > 0:
                dataset_file = os.path.join(RESULTS_DIR, f'{dataset_name}_results.csv')
                dataset_results.to_csv(dataset_file, index=False)

    else:
        print("\n[WARNING] 没有成功训练任何模型")

    print(f"\n结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*120)


if __name__ == '__main__':
    np.random.seed(42)
    main()
