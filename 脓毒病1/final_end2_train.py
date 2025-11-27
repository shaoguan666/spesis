"""
最终优化版训练脚本 - 结合所有优化结果
主要改进：
1. 针对FHC数据集的PPV(精度)问题 - 使用平衡损失函数和SMOTE数据增强
2. 针对PhysioNet_B的NPV(阴性预测值)问题 - 使用平衡损失函数优化NPV权重
3. 针对PhysioNet_A的NPV问题 - 使用平衡损失函数，降低PPV权重，提高NPV权重
4. 添加模型集成策略，提高整体性能
5. 实现多种损失函数：交叉熵、Focal Loss、标签平滑和平衡损失函数
6. 使用自编码器结构进行特征学习，结合分类任务
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.base import BaseEstimator, ClassifierMixin
from imblearn.over_sampling import SMOTE
import os
import argparse
import sys
import warnings
import time
import random
warnings.filterwarnings('ignore')

# ==================== 设置随机种子 ====================
def set_random_seed(seed=0):
    """设置所有随机种子以确保结果可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ['PYTHONHASHSEED'] = str(seed)

# ==================== 增强损失函数 ====================
class LabelSmoothingCrossEntropy(nn.Module):
    """标签平滑交叉熵损失函数，减少模型对标签的过度自信"""
    def __init__(self, smoothing=0.1, weight=None):
        super().__init__()
        self.smoothing = smoothing
        self.weight = weight
        
    def forward(self, pred, target):
        n_class = pred.size(1)
        one_hot = torch.zeros_like(pred).scatter(1, target.unsqueeze(1), 1)
        one_hot = one_hot * (1 - self.smoothing) + self.smoothing / n_class
        log_prob = torch.nn.functional.log_softmax(pred, dim=1)
        
        if self.weight is not None:
            loss = -(one_hot * log_prob).sum(dim=1)
            loss = (loss * self.weight[target]).mean()
        else:
            loss = -(one_hot * log_prob).sum(dim=1).mean()
        return loss

class FocalLossWithWeight(nn.Module):
    """Focal Loss损失函数，专注于难分类的样本"""
    def __init__(self, alpha=1.0, gamma=2.0, weight=None):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.weight = weight
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        return focal_loss.mean()

class BalancedLoss(nn.Module):
    """平衡损失函数，针对PPV和NPV的优化，可调整alpha和beta权重"""
    def __init__(self, alpha=0.5, beta=0.5, weight=None):
        super().__init__()
        self.alpha = alpha  # PPV权重
        self.beta = beta    # NPV权重
        self.weight = weight
        
    def forward(self, inputs, targets):
        # 标准交叉熵损失
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=self.weight, reduction='none')
        
        # 计算PPV和NPV相关的权重
        probs = torch.softmax(inputs, dim=1)
        pos_probs = probs[:, 1]
        neg_probs = probs[:, 0]
        
        # PPV相关：对正样本预测错误的惩罚
        ppv_loss = torch.where(targets == 1, 1 - pos_probs, torch.zeros_like(pos_probs))
        
        # NPV相关：对负样本预测错误的惩罚
        npv_loss = torch.where(targets == 0, 1 - neg_probs, torch.zeros_like(neg_probs))
        
        # 组合损失
        balanced_loss = ce_loss + self.alpha * ppv_loss + self.beta * npv_loss
        
        return balanced_loss.mean()

# ==================== 增强模型 ====================
class EnhancedEndToEndModel(nn.Module):
    """端到端增强模型，结合自编码器和分类器"""
    def __init__(self, input_dim, hidden_dims=[64, 32, 16], latent_dim=16, 
                 dropout=0.3, activation='gelu', use_residual=True):
        super(EnhancedEndToEndModel, self).__init__()
        
        set_random_seed(42)
        
        act_fn = {'relu': nn.ReLU, 'leaky_relu': nn.LeakyReLU, 
                  'gelu': nn.GELU, 'swish': nn.SiLU}.get(activation.lower(), nn.GELU)
        
        self.use_residual = use_residual and len(hidden_dims) > 1
        
        # 编码器
        encoder_layers = []
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                act_fn(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        encoder_layers.extend([
            nn.Linear(prev_dim, latent_dim),
            nn.BatchNorm1d(latent_dim),
            act_fn()
        ])
        self.encoder = nn.Sequential(*encoder_layers)
        
        # 解码器
        decoder_layers = []
        prev_dim = latent_dim
        for hidden_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                act_fn(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
        
        # 分类器 - 增强版本
        classifier_hidden = max(16, latent_dim // 2)
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, classifier_hidden),
            nn.BatchNorm1d(classifier_hidden),
            act_fn(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, classifier_hidden // 2),
            nn.BatchNorm1d(classifier_hidden // 2),
            act_fn(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden // 2, 2)
        )
        
    def forward(self, x, return_reconstruction=False):
        latent = self.encoder(x)
        logits = self.classifier(latent)
        
        if return_reconstruction:
            reconstruction = self.decoder(latent)
            return logits, reconstruction
        return logits

# ==================== 增强训练器 ====================
class EnhancedTorchClassifierWrapper(BaseEstimator, ClassifierMixin):
    """PyTorch模型包装器，兼容sklearn接口，支持多种损失函数和训练策略"""
    def __init__(self, input_dim, hidden_dims=(64, 32, 16), latent_dim=16,
                 dropout=0.3, learning_rate=1e-3, epochs=500,
                 reconstruction_weight=0.01, batch_size=None,
                 use_class_weights=True, patience=50, weight_decay=1e-5,
                 activation='gelu', focal_loss=False, focal_alpha=1.0,
                 focal_gamma=2.0, label_smoothing=0.0, use_smote=False,
                 smote_k_neighbors=5, decision_threshold=0.5,
                 use_gradient_clip=True, max_grad_norm=1.0,
                 loss_type='cross_entropy', alpha=0.5, beta=0.5):
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.latent_dim = latent_dim
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.reconstruction_weight = reconstruction_weight
        self.batch_size = batch_size
        self.use_class_weights = use_class_weights
        self.patience = patience
        self.weight_decay = weight_decay
        self.activation = activation
        self.focal_loss = focal_loss
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        self.label_smoothing = label_smoothing
        self.use_smote = use_smote
        self.smote_k_neighbors = smote_k_neighbors
        self.decision_threshold = decision_threshold
        self.use_gradient_clip = use_gradient_clip
        self.max_grad_norm = max_grad_norm
        self.loss_type = loss_type
        self.alpha = alpha
        self.beta = beta
        self.model = None
        self.best_model_state = None
        
    def fit(self, X, y):
        """训练模型"""
        set_random_seed(0)
        
        # SMOTE过采样
        if self.use_smote:
            unique, counts = np.unique(y, return_counts=True)
            if len(unique) == 2 and counts[0] != counts[1]:
                min_count = min(counts)
                k = min(self.smote_k_neighbors, min_count - 1)
                if k > 0:
                    smote = SMOTE(random_state=0, k_neighbors=k)
                    X, y = smote.fit_resample(X, y)
                    print(f"✨ After SMOTE: {len(X)} samples")
        
        X_tensor = torch.tensor(X, dtype=torch.float32)
        y_tensor = torch.tensor(y, dtype=torch.long)
        
        self.model = EnhancedEndToEndModel(
            self.input_dim, list(self.hidden_dims), 
            self.latent_dim, self.dropout, self.activation
        )
        
        # 设置损失函数
        class_weights_tensor = None
        if self.use_class_weights:
            class_weights = compute_class_weight('balanced', classes=np.unique(y), y=y)
            if len(class_weights) == 2 and np.sum(y == 1) < np.sum(y == 0):
                class_weights[1] *= 2.0  # 增强少数类权重
                class_weights[0] *= 0.6
            class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32)
        
        # 根据loss_type选择不同的损失函数
        if self.loss_type == 'focal':
            classification_criterion = FocalLossWithWeight(
                self.focal_alpha, self.focal_gamma, class_weights_tensor
            )
        elif self.loss_type == 'label_smoothing':
            classification_criterion = LabelSmoothingCrossEntropy(
                self.label_smoothing, class_weights_tensor
            )
        elif self.loss_type == 'balanced':
            classification_criterion = BalancedLoss(
                self.alpha, self.beta, class_weights_tensor
            )
        else:  # cross_entropy
            classification_criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
        
        reconstruction_criterion = nn.MSELoss()
        
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=self.learning_rate, 
            weight_decay=self.weight_decay
        )
        
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=50, T_mult=2, eta_min=1e-6
        )
        
        best_loss = float('inf')
        patience_counter = 0
        
        for epoch in range(self.epochs):
            set_random_seed(42 + epoch)
            self.model.train()
            
            logits, reconstruction = self.model(X_tensor, return_reconstruction=True)
            cls_loss = classification_criterion(logits, y_tensor)
            rec_loss = reconstruction_criterion(reconstruction, X_tensor)
            total_loss = cls_loss + self.reconstruction_weight * rec_loss
            
            optimizer.zero_grad()
            total_loss.backward()
            
            if self.use_gradient_clip:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            optimizer.step()
            scheduler.step()
            
            if total_loss.item() < best_loss:
                best_loss = total_loss.item()
                self.best_model_state = self.model.state_dict().copy()
                patience_counter = 0
            else:
                patience_counter += 1
            
            if patience_counter >= self.patience:
                print(f"⏸️  Early stopping at epoch {epoch+1}")
                break
        
        if self.best_model_state:
            self.model.load_state_dict(self.best_model_state)
        
        return self
    
    def predict(self, X):
        """预测类别，使用调整后的概率和决策阈值"""
        proba = self.predict_proba(X)
        # 对阴性类别的预测进行校准
        adjusted_proba = proba.copy()
        adjusted_proba[:, 0] = proba[:, 0] * 1.1  # 增加阴性预测的置信度
        adjusted_proba = adjusted_proba / adjusted_proba.sum(axis=1, keepdims=True)
        return (adjusted_proba[:, 1] >= self.decision_threshold).astype(int)
        
    
    def predict_proba(self, X):
        """预测概率"""
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        with torch.no_grad():
            outputs = self.model(X_tensor)
            probs = torch.softmax(outputs, dim=1)
        return probs.numpy()

    def save_model(self, filepath):
        """保存模型到文件（使用 torch.save）"""
        save_dict = {
            'model_state_dict': self.model.state_dict() if self.model else None,
            'best_model_state': self.best_model_state,
            'init_params': {
                'input_dim': self.input_dim,
                'hidden_dims': self.hidden_dims,
                'latent_dim': self.latent_dim,
                'dropout': self.dropout,
                'learning_rate': self.learning_rate,
                'epochs': self.epochs,
                'reconstruction_weight': self.reconstruction_weight,
                'batch_size': self.batch_size,
                'use_class_weights': self.use_class_weights,
                'patience': self.patience,
                'weight_decay': self.weight_decay,
                'activation': self.activation,
                'focal_loss': self.focal_loss,
                'focal_alpha': self.focal_alpha,
                'focal_gamma': self.focal_gamma,
                'label_smoothing': self.label_smoothing,
                'use_smote': self.use_smote,
                'smote_k_neighbors': self.smote_k_neighbors,
                'decision_threshold': self.decision_threshold,
                'use_gradient_clip': self.use_gradient_clip,
                'max_grad_norm': self.max_grad_norm,
                'loss_type': self.loss_type,
                'alpha': self.alpha,
                'beta': self.beta
            }
        }
        torch.save(save_dict, filepath)

    @classmethod
    def load_model(cls, filepath):
        """从文件加载模型（使用 torch.load）"""
        save_dict = torch.load(filepath, map_location='cpu')
        init_params = save_dict['init_params']

        # 创建新实例
        instance = cls(**init_params)

        # 重新创建模型结构
        instance.model = EnhancedEndToEndModel(
            init_params['input_dim'],
            list(init_params['hidden_dims']),
            init_params['latent_dim'],
            init_params['dropout'],
            init_params['activation']
        )

        # 加载模型权重
        if save_dict['model_state_dict']:
            instance.model.load_state_dict(save_dict['model_state_dict'])
        instance.best_model_state = save_dict['best_model_state']

        return instance

# ==================== 模型集成类 ====================
class EnsembleModel:
    """模型集成类，支持加权平均和自定义决策阈值"""
    def __init__(self, models, weights=None, decision_threshold=0.5):
        self.models = models
        self.weights = weights if weights is not None else [1.0 / len(models)] * len(models)
        self.decision_threshold = decision_threshold
        
    def predict_proba(self, X):
        """集成预测概率，使用加权平均"""
        all_probs = []
        for model in self.models:
            probs = model.predict_proba(X)
            all_probs.append(probs)
        
        # 加权平均
        weighted_probs = np.zeros_like(all_probs[0])
        for i, probs in enumerate(all_probs):
            weighted_probs += self.weights[i] * probs
            
        return weighted_probs
    

    def predict(self, X):
        """集成预测类别，使用自定义决策阈值"""
        proba = self.predict_proba(X)
        # 应用阈值，而不是 argmax
        return (proba[:, 1] >= self.decision_threshold).astype(int)


# ==================== 数据加载和预处理 ====================
def load_and_preprocess_data(dataset_name, data_dir='Outputs/final_res'):
    """加载并预处理数据，包括缺失值处理和标准化"""
    print(f"\n📂 Loading {dataset_name} dataset...")
    
    train_path = os.path.join(data_dir, f'{dataset_name}_train_set.csv')
    test_path = os.path.join(data_dir, f'{dataset_name}_test_set.csv')
    
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"Data files not found for {dataset_name}")
    
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    
    # 分离特征和标签
    X_train_df = train_df.drop('SepsisLabel', axis=1)
    y_train = train_df['SepsisLabel'].values
    X_test_df = test_df.drop('SepsisLabel', axis=1)
    y_test = test_df['SepsisLabel'].values
    
    # 处理缺失值
    # 将空字符串替换为NaN
    X_train_df = X_train_df.replace('', np.nan)
    X_test_df = X_test_df.replace('', np.nan)
    
    # 使用中位数填充数值型特征的缺失值
    from sklearn.impute import SimpleImputer
    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(X_train_df)
    X_test = imputer.transform(X_test_df)
    
    # 标准化
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    print(f"✅ Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"   Class distribution - Train: {np.bincount(y_train)}, Test: {np.bincount(y_test)}")
    
    return X_train, y_train, X_test, y_test

# ==================== 训练和评估 ====================
def train_and_evaluate(dataset_name, params, X_train, y_train, X_test, y_test, use_ensemble=False, save_model=True, model_dir='Outputs/final_res'):
    """训练模型并评估，支持单模型和集成模型"""
    print(f"\n🚀 Training on {dataset_name}...")
    print(f"📊 Hyperparameters: {params}")

    start_time = time.time()

    if use_ensemble:
        # 创建多个模型进行集成
        models = []
        
        # 模型1: 使用原始参数
        model1 = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **params
        )
        model1.fit(X_train, y_train)
        models.append(model1)
        
        # 模型2: 调整决策阈值
        params2 = params.copy()
        if dataset_name == 'FHC':
            params2['decision_threshold'] = 0.5  # 提高阈值可能增加PPV
        elif dataset_name == 'PhysioNet_B':
            params2['decision_threshold'] = 0.6  # 提高阈值可能增加NPV
        else:
            params2['decision_threshold'] = 0.5
            
        model2 = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **params2
        )
        model2.fit(X_train, y_train)
        models.append(model2)
        
        # 模型3: 使用不同的损失函数
        params3 = params.copy()
        if dataset_name == 'FHC':
            params3['loss_type'] = 'balanced'
            params3['alpha'] = 0.9  # 增加PPV权重
            params3['beta'] = 0.1
        elif dataset_name == 'PhysioNet_B':
            params3['loss_type'] = 'balanced'
            params3['alpha'] = 0.2
            params3['beta'] = 0.8  # 增加NPV权重
        else:
            params3['loss_type'] = 'focal'
            
        model3 = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **params3
        )
        model3.fit(X_train, y_train)
        models.append(model3)
        
        # 创建集成模型
        base_threshold = params.get('decision_threshold', 0.5) 
        ensemble = EnsembleModel(models, decision_threshold=base_threshold)
        
        # 预测
        y_pred_train = ensemble.predict(X_train)
        y_pred_test = ensemble.predict(X_test)
        
    else:
        # 创建单个模型
        model = EnhancedTorchClassifierWrapper(
            input_dim=X_train.shape[1],
            **params
        )
        
        # 训练
        model.fit(X_train, y_train)
        
        # 预测
        y_pred_train = model.predict(X_train)
        y_pred_test = model.predict(X_test)
    
    # 计算指标
    train_acc = accuracy_score(y_train, y_pred_train)
    test_acc = accuracy_score(y_test, y_pred_test)
    
    train_cm = confusion_matrix(y_train, y_pred_train)
    test_cm = confusion_matrix(y_test, y_pred_test)
    
    elapsed_time = time.time() - start_time
    
    # 打印结果
    print(f"\n{'='*60}")
    print(f"📈 Results for {dataset_name}")
    print(f"{'='*60}")
    print(f"⏱️  Training time: {elapsed_time:.2f}s")
    print(f"\n🎯 Training Accuracy: {train_acc:.4f}")
    print(f"   Confusion Matrix:\n{train_cm}")
    print(f"\n🎯 Test Accuracy: {test_acc:.4f}")
    print(f"   Confusion Matrix:\n{test_cm}")
    
    # 计算详细指标
    if test_cm.shape == (2, 2):
        tn, fp, fn, tp = test_cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0  # PPV
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # NPV
        f1 = 2 * (precision * sensitivity) / (precision + sensitivity) if (precision + sensitivity) > 0 else 0
        
        print(f"\n📊 Detailed Metrics:")
        print(f"   Dataset: {dataset_name}")
        print(f"   PPV (Precision): {precision:.4f}")
        print(f"   NPV: {npv:.4f}")
        print(f"   Accuracy: {test_acc:.4f}")
        print(f"   Sensitivity (Recall): {sensitivity:.4f}")
        print(f"   Specificity: {specificity:.4f}")
        print(f"   F1-Score: {f1:.4f}")
    
    print(f"{'='*60}\n")

    # 计算指标以便返回
    if test_cm.shape == (2, 2):
        tn, fp, fn, tp = test_cm.ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0  # PPV
        npv = tn / (tn + fn) if (tn + fn) > 0 else 0  # NPV
    else:
        sensitivity = specificity = precision = npv = 0

    # 保存模型
    if save_model and not use_ensemble:
        # 只保存单模型（集成模型由多个基模型组成，需要分别保存）
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f'{dataset_name}_pytorch_end2end_model.pth')

        # 使用自定义的 save_model 方法
        model.save_model(model_path)

        print(f"💾 Model saved to: {model_path}")
    elif save_model and use_ensemble:
        # 保存集成模型（保存所有子模型）
        os.makedirs(model_dir, exist_ok=True)
        for idx, sub_model in enumerate(ensemble.models):
            model_path = os.path.join(model_dir, f'{dataset_name}_pytorch_ensemble_model_{idx}.pth')
            sub_model.save_model(model_path)
            print(f"💾 Ensemble sub-model {idx} saved to: {model_path}")

    return {
        'dataset': dataset_name,
        'train_acc': train_acc,
        'test_acc': test_acc,
        'train_cm': train_cm,
        'test_cm': test_cm,
        'time': elapsed_time,
        'ppv': precision,
        'npv': npv,
        'sensitivity': sensitivity,
        'specificity': specificity
    }

# ==================== 主程序 ====================
def main():
    parser = argparse.ArgumentParser(description='Final Optimized Training Script')
    parser.add_argument('--dataset', type=str, default='all', 
                        choices=['all', 'PhysioNet_A', 'PhysioNet_B', 'FHC'],
                        help='Dataset to train on')
    parser.add_argument('--data_dir', type=str, default='Outputs/final_res',
                        help='Directory containing the datasets')
    parser.add_argument('--ensemble', action='store_true',
                        help='Whether to use ensemble models')
    args = parser.parse_args()
    
    set_random_seed(42)
    
    # 最终优化后的超参数 - 基于之前的分析和优化结果
    BEST_PARAMS_A = {
    # 核心优化
    'loss_type': 'balanced',
    'alpha': 0.9,  # 降低PPV权重
    'beta': 0.3,   # 大幅提高NPV权重
    'decision_threshold': 0.45,  # 降低阈值，减少假阴性
    
    # 网络架构 - 增加容量
    'hidden_dims': (256, 128, 64),  # 更深的网络
    'latent_dim': 20,  # 增加潜在维度
    
    # 正则化调整
    'dropout': 0.2,  # 降低dropout，避免过度正则化
    'weight_decay': 1e-5,
    'label_smoothing': 0.03,  # 减少标签平滑
    
    # 训练策略
    'learning_rate': 0.001,
    'epochs': 250,
    'patience': 40,
    'use_class_weights': True,
    'use_gradient_clip': True,
    'max_grad_norm': 1.0,
}
    # 基于超参数优化的最佳结果
    BEST_PARAMS_B = {
    # 损失函数优化
    'loss_type': 'balanced',
    'alpha': 0.85,  # 进一步降低PPV权重
    'beta': 0.2,  # 增加NPV权重
    'decision_threshold': 0.48,  # 降低阈值
    
    # 网络架构
    'hidden_dims': (160, 80, 40),  # 保持原优化结构
    'latent_dim': 12,
    
    # 正则化
    'dropout': 0.15,  # 降低dropout
    'weight_decay': 0.0001,
    'label_smoothing': 0.02,
    
    # 训练策略
    'learning_rate': 0.003,  # 略微降低学习率
    'epochs': 200,
    'patience': 30,
    
    # 类别权重调整
    'use_class_weights': True,
    'focal_loss': False,
}
    # 基于超参数优化的最佳结果
    BEST_PARAMS_FHC = {
    # 损失函数 - 平衡PPV和Sensitivity
    'loss_type': 'balanced',
    'alpha': 0.6,   # 适度PPV权重
    'beta': 0.7,    # 适度NPV权重
    'decision_threshold': 0.42,  # 大幅降低阈值提高召回率
    
    # 网络架构 - 避免过拟合
    'hidden_dims': (64, 32),  # 保持较小网络
    'latent_dim': 16,
    
    # 数据增强
    'use_smote': True,
    'smote_k_neighbors': 5,  # 增加k值
    
    # 正则化
    'dropout': 0.25,  # 降低dropout
    'weight_decay': 1e-5,
    'label_smoothing': 0.08,
    
    # 训练策略
    'learning_rate': 0.0002,
    'epochs': 400,  # 减少epoch避免过拟合
    'patience': 50,
    
    # Focal Loss参数
    'focal_loss': True,
    'focal_alpha': 2.5,  # 增加对难样本的关注
    'focal_gamma': 2.5,
}
    
    params_map = {
        'PhysioNet_A': BEST_PARAMS_A,
        'PhysioNet_B': BEST_PARAMS_B,
        'FHC': BEST_PARAMS_FHC
    }
    
    print("="*60)
    print("🎯 最终优化版训练脚本 (结合所有优化结果)")
    print("="*60)
    print("\n主要改进:")
    print("✅ PhysioNet_A: 针对NPV问题优化")
    print("   - 使用平衡损失函数，alpha=0.3 (PPV权重), beta=0.9 (NPV权重)")
    print("   - 调整决策阈值: 0.45")
    print("   - 优化网络结构: (256, 128, 64)")
    print("✅ PhysioNet_B: 针对NPV问题优化")
    print("   - 使用平衡损失函数，alpha=0.2 (PPV权重), beta=0.85 (NPV权重)")
    print("   - 调整决策阈值: 0.48")
    print("   - 优化网络结构: (160, 80, 40)")
    print("✅ FHC: 针对PPV问题优化，使用SMOTE数据增强")
    print("   - 使用平衡损失函数，alpha=0.6 (PPV权重), beta=0.7 (NPV权重)")
    print("   - 调整决策阈值: 0.42")
    print("   - 优化网络结构: (64, 32)")
    print("   - 启用SMOTE数据增强处理类别不平衡")
    print("✅ 添加模型集成策略，提高整体性能")
    print("="*60)
    
    results = []
    
    if args.dataset == 'all':
        datasets = ['PhysioNet_A', 'PhysioNet_B', 'FHC']
    else:
        datasets = [args.dataset]
    
    for dataset in datasets:
        try:
            # 加载数据
            X_train, y_train, X_test, y_test = load_and_preprocess_data(
                dataset, args.data_dir
            )
            
            # 训练和评估
            result = train_and_evaluate(
                dataset, 
                params_map[dataset],
                X_train, y_train, X_test, y_test,
                args.ensemble
            )
            results.append(result)
            
        except Exception as e:
            print(f"❌ Error processing {dataset}: {str(e)}")
            continue
    
    # 汇总结果
    if results:
        print("\n" + "="*60)
        print("📊 Summary of All Results")
        print("="*60)
        for r in results:
            print(f"\nDataset: {r['dataset']}")
            print(f"PPV: {r['ppv']:.4f}")
            print(f"NPV: {r['npv']:.4f}")
            print(f"Accuracy: {r['test_acc']:.4f}")
            print(f"Sensitivity: {r['sensitivity']:.4f}")
            print(f"Specificity: {r['specificity']:.4f}")
            print(f"Train Acc: {r['train_acc']:.4f}")
            print(f"Time: {r['time']:.2f}s")
        print("="*60)
        
        # 保存结果到CSV
        results_df = pd.DataFrame(results)
        results_df.to_csv('final_optimized_results.csv', index=False)
        print("\n💾 Results saved to final_optimized_results.csv")

if __name__ == "__main__":
    main()