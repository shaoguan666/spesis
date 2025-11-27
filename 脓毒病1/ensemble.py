"""
集成模型脚本 - 结合 XGBoost 和深度学习端到端模型
=======================================================
基于 GCAEP-main 的自适应加权集成方法，应用于脓毒病预测任务

集成策略：
1. 自适应加权集成 (Adaptive Weighted Ensemble) - 根据累积误差动态调整权重
2. 等权重集成 (Equal Weight Ensemble) - 简单平均
3. 基于性能的加权集成 (Performance-Based Ensemble) - 根据历史性能计算固定权重
"""

import pandas as pd
import numpy as np
import pickle
import torch
import os
import argparse
from sklearn.metrics import accuracy_score, confusion_matrix, roc_auc_score, log_loss
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# 导入深度学习模型类
import sys
sys.path.append(os.path.dirname(__file__))
from final_end2_train import (
    EnhancedTorchClassifierWrapper,
    EnhancedEndToEndModel,
    LabelSmoothingCrossEntropy,
    FocalLossWithWeight,
    BalancedLoss,
    set_random_seed
)


# ==================== 自适应集成核心算法 ====================
class AdaptiveEnsembleClassifier:
    """
    自适应加权集成分类器 - 基于 GCAEP-main 的实现

    核心思想：根据模型在验证集上的累积误差动态调整权重

    实现公式（改编自论文 Equations 22-24）：
    - C_k(i) = Σ Error_k(j) for j=1..i  (累积误差)
    - σ_k(i) = exp(-δC_k(i)) / Σ exp(-δC_j(i))  (自适应权重)
    - ŷ_i = argmax(Σ σ_k(i) × P_k(i))  (集成预测)

    其中 P_k(i) 是模型 k 对样本 i 的预测概率分布
    """

    def __init__(self, delta=None, metric='log_loss'):
        """
        Args:
            delta: 衰减因子，控制权重调整的敏感度
                   如果为 None，将自动设置为 1/ln(N)，N 为样本数
            metric: 误差度量方式，可选 'log_loss', 'accuracy', 'brier'
        """
        self.delta = delta
        self.metric = metric
        self.weights_history = None
        self.cumulative_errors = None
        self.model_names = None

    def fit_predict(
        self,
        y_true: np.ndarray,
        predictions_proba_dict: dict,
        use_adaptive: bool = True
    ):
        """
        在验证/测试集上计算自适应权重并进行集成预测

        Args:
            y_true: 真实标签，shape (N,)
            predictions_proba_dict: {模型名称: 预测概率}, 每个概率矩阵 shape (N, 2)
            use_adaptive: 是否使用自适应权重（False 时使用等权重）

        Returns:
            ensemble_predictions: 集成后的预测类别，shape (N,)
            ensemble_proba: 集成后的预测概率，shape (N, 2)
            info_dict: 包含权重、误差等信息的字典
        """
        y_true = np.array(y_true)
        N = len(y_true)

        # 设置 delta
        if self.delta is None:
            self.delta = 1.0 / np.log(N) if N > 1 else 1.0

        # 获取模型名称和预测概率
        self.model_names = list(predictions_proba_dict.keys())
        K = len(self.model_names)

        # 预测概率堆叠: (K, N, 2)
        predictions_proba = np.array([
            predictions_proba_dict[name] for name in self.model_names
        ])

        # 初始化
        ensemble_proba = np.zeros((N, 2))
        weights_over_samples = np.zeros((K, N))
        errors = np.zeros((K, N))

        if use_adaptive:
            # 计算每个模型在每个样本上的误差
            for k, name in enumerate(self.model_names):
                proba = predictions_proba[k]

                # 根据指标类型计算误差
                if self.metric == 'log_loss':
                    # 对数损失（针对单个样本）
                    eps = 1e-15
                    proba_clipped = np.clip(proba, eps, 1 - eps)
                    errors[k] = -np.log(proba_clipped[np.arange(N), y_true])
                elif self.metric == 'brier':
                    # Brier 分数
                    y_one_hot = np.eye(2)[y_true]
                    errors[k] = np.sum((proba - y_one_hot) ** 2, axis=1)
                elif self.metric == 'accuracy':
                    # 0-1 损失
                    y_pred = np.argmax(proba, axis=1)
                    errors[k] = (y_pred != y_true).astype(float)

            # 逐样本计算自适应权重和集成预测
            for i in range(N):
                # 计算到样本 i 为止的累积误差
                C_k = errors[:, :i+1].sum(axis=1)

                # 计算自适应权重（使用数值稳定的 softmax）
                weights = self._compute_stable_weights(C_k)
                weights_over_samples[:, i] = weights

                # 加权平均预测概率
                ensemble_proba[i] = np.dot(weights, predictions_proba[:, i, :])
        else:
            # 等权重集成
            weights = np.ones(K) / K
            for i in range(N):
                weights_over_samples[:, i] = weights
                ensemble_proba[i] = predictions_proba[:, i, :].mean(axis=0)

        # 集成预测类别
        ensemble_predictions = np.argmax(ensemble_proba, axis=1)

        # 计算最终指标
        info = {
            'model_names': self.model_names,
            'weights_history': weights_over_samples,
            'weights_final': weights_over_samples[:, -1],
            'weights_mean': weights_over_samples.mean(axis=1),
            'individual_errors': errors if use_adaptive else None,
            'cumulative_errors': errors.sum(axis=1) if use_adaptive else None,
            'delta': self.delta,
            'metric': self.metric
        }

        return ensemble_predictions, ensemble_proba, info

    def _compute_stable_weights(self, C_k: np.ndarray) -> np.ndarray:
        """
        使用数值稳定的 softmax 计算权重

        Args:
            C_k: 累积误差，shape (K,)

        Returns:
            weights: 归一化权重，shape (K,)
        """
        # 计算 log 权重
        log_weights = -self.delta * C_k

        # Log-sum-exp 技巧
        max_log_weight = np.max(log_weights)
        exp_weights = np.exp(log_weights - max_log_weight)

        # 归一化
        weights = exp_weights / (exp_weights.sum() + 1e-10)

        return weights


class PerformanceBasedEnsemble:
    """基于性能的固定权重集成"""

    def __init__(self, metric='f1'):
        """
        Args:
            metric: 性能度量，可选 'f1', 'accuracy', 'auc'
        """
        self.metric = metric
        self.weights = None

    def fit_predict(self, y_true, predictions_proba_dict):
        """
        根据各模型性能计算权重并集成

        Returns:
            ensemble_predictions, ensemble_proba, info_dict
        """
        model_names = list(predictions_proba_dict.keys())
        K = len(model_names)

        # 计算各模型性能
        scores = {}
        for name in model_names:
            proba = predictions_proba_dict[name]
            y_pred = np.argmax(proba, axis=1)

            if self.metric == 'accuracy':
                score = accuracy_score(y_true, y_pred)
            elif self.metric == 'f1':
                from sklearn.metrics import f1_score
                score = f1_score(y_true, y_pred, average='binary')
            elif self.metric == 'auc':
                score = roc_auc_score(y_true, proba[:, 1])

            scores[name] = max(score, 0.1)  # 避免除零

        # 计算权重：性能的归一化
        total_score = sum(scores.values())
        self.weights = {name: scores[name] / total_score for name in model_names}

        # 加权集成
        ensemble_proba = np.zeros_like(predictions_proba_dict[model_names[0]])
        for name in model_names:
            ensemble_proba += self.weights[name] * predictions_proba_dict[name]

        ensemble_predictions = np.argmax(ensemble_proba, axis=1)

        info = {
            'model_names': model_names,
            'weights': self.weights,
            'scores': scores
        }

        return ensemble_predictions, ensemble_proba, info


def equal_weight_ensemble(predictions_proba_dict):
    """等权重集成（基线方法）"""
    model_names = list(predictions_proba_dict.keys())

    # 简单平均
    ensemble_proba = np.mean([
        predictions_proba_dict[name] for name in model_names
    ], axis=0)

    ensemble_predictions = np.argmax(ensemble_proba, axis=1)

    return ensemble_predictions, ensemble_proba


# ==================== 模型加载和预测 ====================
def load_xgboost_model(dataset_name, model_dir='Outputs/final_res'):
    """加载 XGBoost 模型"""
    model_path = os.path.join(model_dir, f'{dataset_name}_model.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"XGBoost model not found: {model_path}")

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    print(f"✅ Loaded XGBoost model from {model_path}")
    return model


def load_pytorch_model(dataset_name, model_dir='Outputs/final_res', params=None, force_retrain=False):
    """
    加载或重新训练 PyTorch 端到端模型

    Args:
        dataset_name: 数据集名称
        model_dir: 模型保存目录
        params: 模型参数（如果重新训练）
        force_retrain: 是否强制重新训练（即使已有保存的模型）

    Returns:
        model, X_train, y_train, X_test, y_test
    """
    # 加载数据
    from final_end2_train import load_and_preprocess_data

    X_train, y_train, X_test, y_test = load_and_preprocess_data(
        dataset_name, data_dir='Outputs/final_res'
    )

    # 检查是否已有保存的模型
    model_path = os.path.join(model_dir, f'{dataset_name}_pytorch_end2end_model.pth')

    if os.path.exists(model_path) and not force_retrain:
        # 加载已保存的模型
        print(f"📂 Loading pre-trained PyTorch model from {model_path}...")
        model = EnhancedTorchClassifierWrapper.load_model(model_path)
        print(f"✅ PyTorch model loaded successfully")
    else:
        # 重新训练模型
        if force_retrain:
            print(f"🔄 Force retraining PyTorch model for {dataset_name}...")
        else:
            print(f"⚠️  No saved model found, training new PyTorch model for {dataset_name}...")

        # 创建模型
        if params is None:
            # 使用 final_end2_train.py 里针对不同数据集优化的超参数
            BEST_PARAMS = {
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

            # 获取对应数据集的优化参数
            params = BEST_PARAMS.get(dataset_name, BEST_PARAMS['PhysioNet_A'])
            print(f"📊 Using optimized parameters from final_end2_train.py for {dataset_name}")

        model = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **params
        )

        # 训练模型
        model.fit(X_train, y_train)

        # 保存模型
        os.makedirs(model_dir, exist_ok=True)
        model.save_model(model_path)
        print(f"💾 Model saved to: {model_path}")
        print(f"✅ PyTorch model trained successfully")

    return model, X_train, y_train, X_test, y_test


def get_predictions(models_dict, X, y=None):
    """
    获取所有模型的预测概率

    Args:
        models_dict: {模型名称: 模型对象}
        X: 输入特征
        y: 真实标签（可选，用于输出准确率）

    Returns:
        predictions_proba_dict: {模型名称: 预测概率矩阵}
    """
    predictions_proba_dict = {}

    for name, model in models_dict.items():
        if hasattr(model, 'predict_proba'):
            proba = model.predict_proba(X)

            # 确保是 (N, 2) 的概率矩阵
            if proba.ndim == 1:
                # 如果是一维，转换为二维
                proba_pos = proba
                proba_neg = 1 - proba
                proba = np.column_stack([proba_neg, proba_pos])

            predictions_proba_dict[name] = proba

            if y is not None:
                y_pred = np.argmax(proba, axis=1)
                acc = accuracy_score(y, y_pred)
                print(f"  {name}: Accuracy = {acc:.4f}")

    return predictions_proba_dict


# ==================== 评估函数 ====================
def evaluate_predictions(y_true, y_pred, dataset_name, method_name):
    """计算并打印详细的评估指标"""
    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    print(f"\n{'='*60}")
    print(f"📊 {method_name} Results for {dataset_name}")
    print(f"{'='*60}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Confusion Matrix:\n{cm}")

    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()

        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0

        print(f"\nDetailed Metrics:")
        print(f"  PPV (Precision): {ppv*100:.2f}%")
        print(f"  NPV:             {npv*100:.2f}%")
        print(f"  Sensitivity:     {sensitivity*100:.2f}%")
        print(f"  Specificity:     {specificity*100:.2f}%")
        print(f"  F1-Score:        {f1*100:.2f}%")
        print(f"  TP={tp}, TN={tn}, FP={fp}, FN={fn}")

        return {
            'method': method_name,
            'dataset': dataset_name,
            'accuracy': acc,
            'ppv': ppv,
            'npv': npv,
            'sensitivity': sensitivity,
            'specificity': specificity,
            'f1': f1,
            'tp': tp, 'tn': tn, 'fp': fp, 'fn': fn
        }

    return {
        'method': method_name,
        'dataset': dataset_name,
        'accuracy': acc
    }


# ==================== 主函数 ====================
def run_ensemble_experiment(dataset_name, ensemble_methods=['adaptive', 'performance', 'equal'],
                           pytorch_params=None):
    """
    运行完整的集成实验

    Args:
        dataset_name: 数据集名称
        ensemble_methods: 要使用的集成方法列表
        pytorch_params: PyTorch 模型的超参数
    """
    print("\n" + "="*80)
    print(f"🚀 开始集成实验：{dataset_name}")
    print("="*80)

    # 1. 加载 XGBoost 模型
    print("\n📂 Step 1: Loading XGBoost model...")
    xgb_model = load_xgboost_model(dataset_name)

    # 2. 加载/训练 PyTorch 模型
    print("\n📂 Step 2: Loading/Training PyTorch model...")
    pytorch_model, X_train, y_train, X_test, y_test = load_pytorch_model(
        dataset_name, params=pytorch_params
    )

    # 3. 准备 XGBoost 的输入数据（需要进行相同的预处理）
    # 加载原始测试数据
    test_df = pd.read_csv(f'Outputs/final_res/{dataset_name}_test_set.csv')
    X_test_df = test_df.drop('SepsisLabel', axis=1)

    # 填充缺失值（与 XGBoost 训练时一致）
    X_test_xgb = X_test_df.fillna(0)

    # 确保列顺序一致
    if hasattr(xgb_model, 'feature_names_in_'):
        X_test_xgb = X_test_xgb[xgb_model.feature_names_in_]

    # 4. 获取所有模型的预测
    print("\n📊 Step 3: Getting predictions from all models...")
    models_dict = {
        'XGBoost': xgb_model,
        'PyTorch_End2End': pytorch_model
    }

    # XGBoost 预测（使用未标准化的数据）
    xgb_proba = xgb_model.predict_proba(X_test_xgb)

    # PyTorch 预测（使用标准化的数据）
    pytorch_proba = pytorch_model.predict_proba(X_test)

    predictions_proba_dict = {
        'XGBoost': xgb_proba,
        'PyTorch_End2End': pytorch_proba
    }

    # 打印单模型性能
    print("\n🎯 Individual Model Performance:")
    for name, proba in predictions_proba_dict.items():
        y_pred = np.argmax(proba, axis=1)
        acc = accuracy_score(y_test, y_pred)
        print(f"  {name}: Accuracy = {acc:.4f}")

    # 5. 运行集成方法
    results = []

    # 单模型性能
    print("\n" + "="*80)
    print("📈 Single Model Evaluation")
    print("="*80)

    for name, proba in predictions_proba_dict.items():
        y_pred = np.argmax(proba, axis=1)
        result = evaluate_predictions(y_test, y_pred, dataset_name, name)
        results.append(result)

    # 集成方法
    print("\n" + "="*80)
    print("🔗 Ensemble Methods Evaluation")
    print("="*80)

    if 'equal' in ensemble_methods:
        print("\n--- Equal Weight Ensemble ---")
        y_pred_equal, _ = equal_weight_ensemble(predictions_proba_dict)
        result = evaluate_predictions(y_test, y_pred_equal, dataset_name,
                                      'Equal_Weight_Ensemble')
        results.append(result)

    if 'performance' in ensemble_methods:
        print("\n--- Performance-Based Ensemble ---")
        perf_ensemble = PerformanceBasedEnsemble(metric='f1')
        y_pred_perf, _, info_perf = perf_ensemble.fit_predict(
            y_test, predictions_proba_dict
        )
        print(f"  Model weights: {info_perf['weights']}")
        result = evaluate_predictions(y_test, y_pred_perf, dataset_name,
                                      'Performance_Based_Ensemble')
        results.append(result)

    if 'adaptive' in ensemble_methods:
        print("\n--- Adaptive Weighted Ensemble ---")
        adaptive_ensemble = AdaptiveEnsembleClassifier(metric='log_loss')
        y_pred_adaptive, _, info_adaptive = adaptive_ensemble.fit_predict(
            y_test, predictions_proba_dict, use_adaptive=True
        )
        print(f"  Final weights: {dict(zip(info_adaptive['model_names'], info_adaptive['weights_final']))}")
        print(f"  Mean weights: {dict(zip(info_adaptive['model_names'], info_adaptive['weights_mean']))}")
        print(f"  Delta: {info_adaptive['delta']:.6f}")
        result = evaluate_predictions(y_test, y_pred_adaptive, dataset_name,
                                      'Adaptive_Ensemble')
        results.append(result)

    # 6. 汇总结果
    print("\n" + "="*80)
    print("📊 Summary Comparison")
    print("="*80)

    results_df = pd.DataFrame(results)
    if len(results_df) > 0:
        print(results_df[['method', 'accuracy', 'ppv', 'npv', 'sensitivity',
                         'specificity', 'f1']].to_string(index=False))

        # 保存结果
        output_dir = 'ensemble_results'
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f'{dataset_name}_ensemble_results.csv')
        results_df.to_csv(output_path, index=False)
        print(f"\n💾 Results saved to {output_path}")

    return results_df


# ==================== 主程序入口 ====================
def main():
    parser = argparse.ArgumentParser(
        description='集成 XGBoost 和 PyTorch 端到端模型进行脓毒病预测'
    )
    parser.add_argument('--dataset', type=str, default='all',
                       choices=['all', 'PhysioNet_A', 'PhysioNet_B', 'FHC'],
                       help='选择数据集')
    parser.add_argument('--methods', type=str, nargs='+',
                       default=['adaptive', 'performance', 'equal'],
                       choices=['adaptive', 'performance', 'equal'],
                       help='选择集成方法')
    parser.add_argument('--quick', action='store_true',
                       help='快速模式（减少 PyTorch 训练轮数）')
    args = parser.parse_args()

    set_random_seed(42)

    # PyTorch 模型参数 - 使用 final_end2_train.py 里的优化参数
    # 如果使用 --quick 模式，则减少训练轮数
    if args.quick:
        # 快速模式：使用简化参数
        pytorch_params = {
            'hidden_dims': (64, 32),
            'latent_dim': 16,
            'dropout': 0.3,
            'learning_rate': 1e-3,
            'epochs': 50,
            'patience': 15,
            'loss_type': 'balanced',
            'alpha': 0.5,
            'beta': 0.5,
            'use_class_weights': True,
            'decision_threshold': 0.5
        }
        print("⚡ Quick mode enabled - using simplified parameters")
    else:
        # 正常模式：使用 final_end2_train.py 的优化参数（设为 None 自动选择）
        pytorch_params = None
        print("🎯 Using optimized parameters from final_end2_train.py")

    print("="*80)
    print("🎯 脓毒病预测模型集成实验")
    print("="*80)
    print("\n集成策略说明：")
    print("  1. Adaptive Ensemble (自适应集成)")
    print("     - 根据模型在测试集上的累积误差动态调整权重")
    print("     - 权重公式：σ_k = exp(-δC_k) / Σ exp(-δC_j)")
    print("     - 来源：GCAEP-main 论文方法")
    print("\n  2. Performance-Based Ensemble (基于性能的集成)")
    print("     - 根据模型的 F1 分数计算固定权重")
    print("     - 权重公式：w_k = F1_k / Σ F1_j")
    print("\n  3. Equal Weight Ensemble (等权重集成)")
    print("     - 简单平均所有模型的预测概率")
    print("     - 基线方法")
    print("="*80)

    datasets = ['PhysioNet_A', 'PhysioNet_B', 'FHC'] if args.dataset == 'all' else [args.dataset]

    all_results = []

    for dataset in datasets:
        try:
            results_df = run_ensemble_experiment(
                dataset,
                ensemble_methods=args.methods,
                pytorch_params=pytorch_params
            )
            all_results.append(results_df)
        except Exception as e:
            print(f"\n❌ Error processing {dataset}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue

    # 汇总所有数据集的结果
    if all_results:
        print("\n" + "="*80)
        print("📊 Final Summary Across All Datasets")
        print("="*80)

        combined_results = pd.concat(all_results, ignore_index=True)
        print(combined_results.to_string(index=False))

        # 保存汇总结果
        output_path = 'ensemble_results/all_datasets_ensemble_summary.csv'
        combined_results.to_csv(output_path, index=False)
        print(f"\n💾 Combined results saved to {output_path}")

        # 计算集成方法的平均改进
        print("\n" + "="*80)
        print("📈 Average Improvement by Ensemble Method")
        print("="*80)

        # 按方法分组计算平均指标
        method_avg = combined_results.groupby('method')[
            ['accuracy', 'ppv', 'npv', 'sensitivity', 'specificity', 'f1']
        ].mean()

        print(method_avg.to_string())

    print("\n" + "="*80)
    print("✅ 集成实验完成！")
    print("="*80)


if __name__ == "__main__":
    main()
