"""
Gaussian Copula Imputation for Sepsis Prediction
================================================
基于高斯 Copula 的插补方法
Reference: Zhao & Udell (KDD 2020) "Missing Value Imputation for Mixed Data via Gaussian Copula"
         https://github.com/udellgroup/mixedgcImp

适用数据集：
- PhysioNet_A: PhysioNet Challenge 2019 Dataset A
- PhysioNet_B: PhysioNet Challenge 2019 Dataset B
- FHC: First Hospital of China Dataset
"""

import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import norm
import os
import warnings
warnings.filterwarnings('ignore')

# ========================================
# Configuration
# ========================================

INPUT_DIR = 'Outputs/final_res'
OUTPUT_DIR = 'imputed_data/gc'

DATASET_NAMES = [
    'PhysioNet_A',
    'PhysioNet_B',
    'FHC'
]

# 数据集类型（只有train和test，没有val）
DATASET_TYPES = ['train_set', 'test_set']

# GC algorithm parameters
MAX_ITER = 20           # Maximum EM iterations (减少以加快速度)
TOLERANCE = 1e-3        # Convergence tolerance (放宽容差)
RANDOM_SEED = 42


# ========================================
# Core Functions: Gaussian Copula Imputation
# ========================================

class GaussianCopulaImputer:
    """
    Gaussian Copula Imputation using EM algorithm
    
    Algorithm:
    1. Transform data to latent Gaussian space via rank-based transformation
    2. Estimate correlation matrix Sigma using EM algorithm
    3. Impute missing values in latent space
    4. Transform back to original space
    """
    
    def __init__(self, max_iter=50, tol=1e-4, verbose=False):
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.Sigma = None
        self.marginal_params = None
        self.convergence_history = []
        self.is_fitted = False

    def fit(self, X):
        """
        在训练数据上学习参数（marginal_params 和 Sigma）

        Args:
            X: np.ndarray, shape (n_samples, n_features)

        Returns:
            self
        """
        X = np.array(X, dtype=float)

        if self.verbose:
            print(f"    Fitting GC imputer: shape={X.shape}")

        # Step 1: Transform to latent space and learn marginal parameters
        Z, self.marginal_params = self._to_latent_space(X)

        # Step 2: Initialize correlation matrix
        self.Sigma = self._initialize_correlation(Z)

        # Step 3: EM algorithm to estimate Sigma
        self._em_algorithm(Z, X)

        self.is_fitted = True
        return self

    def transform(self, X):
        """
        使用学习到的参数对新数据进行插补

        Args:
            X: np.ndarray, shape (n_samples, n_features)

        Returns:
            X_imputed: np.ndarray, imputed data matrix
        """
        if not self.is_fitted:
            raise ValueError("Imputer must be fitted before transform. Call fit() first.")

        X = np.array(X, dtype=float)

        if self.verbose:
            print(f"    Transforming data: shape={X.shape}")
            print(f"    Missing values: {np.isnan(X).sum()}")

        # Step 1: Transform to latent space using TRAINING marginal params
        Z = self._transform_to_latent(X, self.marginal_params)

        # Step 2: Impute in latent space using learned Sigma
        Z_imputed = self._impute_latent(Z, X)

        # Step 3: Transform back to original space
        X_imputed = self._to_original_space(Z_imputed, self.marginal_params, X)

        if self.verbose:
            print(f"    Final missing values: {np.isnan(X_imputed).sum()}")

        return X_imputed

    def fit_transform(self, X):
        """
        Fit on X and then transform X (convenience method)

        Args:
            X: np.ndarray, shape (n_samples, n_features)

        Returns:
            X_imputed: np.ndarray, imputed data matrix
        """
        return self.fit(X).transform(X)
    
    def _to_latent_space(self, X):
        """
        Transform data to latent Gaussian space using rank-based transformation
        
        Z[i,j] = Φ^(-1)(F_j(X[i,j]))
        where F_j is the empirical CDF of column j
        """
        n, p = X.shape
        Z = np.zeros_like(X)
        marginal_params = []
        
        for j in range(p):
            col = X[:, j]
            observed_mask = ~np.isnan(col)
            observed_values = col[observed_mask]
            
            if len(observed_values) == 0:
                # Column entirely missing - use zeros
                Z[:, j] = 0
                marginal_params.append({
                    'type': 'empty',
                    'values': np.array([]),
                    'ranks': np.array([])
                })
                continue
            
            # Store original values for inverse transformation
            unique_values = np.unique(observed_values)
            n_unique = len(unique_values)
            
            # Determine if continuous or discrete
            if n_unique > 20 or n_unique == len(observed_values):
                col_type = 'continuous'
            else:
                col_type = 'discrete'
            
            # Compute empirical CDF using ranking
            n_obs = len(observed_values)
            
            # For observed values: transform to latent space
            ranks = stats.rankdata(observed_values, method='average')
            # Use (rank)/(n+1) to avoid boundary issues
            uniform_values = ranks / (n_obs + 1)
            Z[observed_mask, j] = norm.ppf(uniform_values)
            
            # For missing values: initialize with column mean (will be updated by EM)
            Z[~observed_mask, j] = 0
            
            # Store marginal parameters for inverse transformation
            marginal_params.append({
                'type': col_type,
                'values': observed_values,
                'n_obs': n_obs,
                'unique_values': unique_values
            })
        
        return Z, marginal_params

    def _transform_to_latent(self, X, marginal_params):
        """
        使用训练集的 marginal_params 将新数据转换到潜在空间
        （用于 transform 方法）

        Args:
            X: 新数据
            marginal_params: 从训练集学习的边缘参数

        Returns:
            Z: 潜在空间表示
        """
        n, p = X.shape
        Z = np.zeros_like(X)

        for j in range(p):
            col = X[:, j]
            params = marginal_params[j]
            observed_mask = ~np.isnan(col)

            if params['type'] == 'empty':
                Z[:, j] = 0
                continue

            # 使用训练集的值来转换
            train_values = params['values']
            n_obs = len(train_values)

            if n_obs == 0:
                Z[:, j] = 0
                continue

            # 对于观测值:转换到潜在空间
            if observed_mask.any():
                observed_values = col[observed_mask]

                # 计算在训练集分布中的秩
                # 对每个观测值,找到它在训练集中的位置
                ranks = np.zeros(len(observed_values))
                for i, val in enumerate(observed_values):
                    # 计算有多少训练值小于等于当前值
                    rank = np.sum(train_values <= val) + 0.5
                    ranks[i] = rank

                # 转换到 uniform
                uniform_values = ranks / (n_obs + 1)
                uniform_values = np.clip(uniform_values, 1e-10, 1 - 1e-10)
                Z[observed_mask, j] = norm.ppf(uniform_values)

            # 缺失值初始化为0
            Z[~observed_mask, j] = 0

        return Z

    def _impute_latent(self, Z, X_original):
        """
        在潜在空间中插补缺失值（使用已学习的 Sigma）

        Args:
            Z: 潜在空间数据
            X_original: 原始数据（用于确定哪些值缺失）

        Returns:
            Z_imputed: 插补后的潜在空间数据
        """
        Z_imputed = Z.copy()
        n, p = Z.shape

        # 对每一行进行条件插补
        for i in range(n):
            row = Z_imputed[i, :]
            missing_mask = np.isnan(X_original[i, :])

            if missing_mask.any():
                observed_mask = ~missing_mask

                if observed_mask.any():
                    obs_idx = np.where(observed_mask)[0]
                    mis_idx = np.where(missing_mask)[0]

                    Sigma_oo = self.Sigma[np.ix_(obs_idx, obs_idx)]
                    Sigma_mo = self.Sigma[np.ix_(mis_idx, obs_idx)]

                    try:
                        Sigma_oo_inv = np.linalg.inv(Sigma_oo)
                        Z_obs = row[observed_mask]
                        Z_mis_imputed = Sigma_mo @ Sigma_oo_inv @ Z_obs
                        Z_imputed[i, missing_mask] = Z_mis_imputed
                    except np.linalg.LinAlgError:
                        Sigma_oo_inv = np.linalg.pinv(Sigma_oo)
                        Z_obs = row[observed_mask]
                        Z_mis_imputed = Sigma_mo @ Sigma_oo_inv @ Z_obs
                        Z_imputed[i, missing_mask] = Z_mis_imputed

        return Z_imputed

    def _initialize_correlation(self, Z):
        """
        Initialize correlation matrix using pairwise complete observations
        """
        n, p = Z.shape
        Sigma = np.eye(p)
        
        for i in range(p):
            for j in range(i+1, p):
                # Find rows where both columns are observed
                mask = ~(np.isnan(Z[:, i]) | np.isnan(Z[:, j]))
                if mask.sum() > 1:
                    corr = np.corrcoef(Z[mask, i], Z[mask, j])[0, 1]
                    if not np.isnan(corr):
                        Sigma[i, j] = Sigma[j, i] = corr
        
        # Ensure positive definite
        Sigma = self._nearest_positive_definite(Sigma)
        
        return Sigma
    
    def _em_algorithm(self, Z, X):
        """
        EM algorithm to estimate Sigma（只用于训练，不返回插补后的数据）

        E-step: Estimate missing Z values given current Sigma
        M-step: Update Sigma given complete Z
        """
        Z_imputed = Z.copy()
        n, p = Z.shape

        for iteration in range(self.max_iter):
            Z_old = Z_imputed.copy()

            # E-step: Impute missing values row by row
            for i in range(n):
                row = Z_imputed[i, :]
                missing_mask = np.isnan(X[i, :])  # Use original X to determine missing

                if missing_mask.any():
                    observed_mask = ~missing_mask

                    if observed_mask.any():
                        # Conditional expectation: E[Z_mis | Z_obs]
                        obs_idx = np.where(observed_mask)[0]
                        mis_idx = np.where(missing_mask)[0]

                        Sigma_oo = self.Sigma[np.ix_(obs_idx, obs_idx)]
                        Sigma_mo = self.Sigma[np.ix_(mis_idx, obs_idx)]

                        try:
                            Sigma_oo_inv = np.linalg.inv(Sigma_oo)
                            Z_obs = row[observed_mask]
                            Z_mis_imputed = Sigma_mo @ Sigma_oo_inv @ Z_obs
                            Z_imputed[i, missing_mask] = Z_mis_imputed
                        except np.linalg.LinAlgError:
                            # Singular matrix - use pseudo-inverse
                            Sigma_oo_inv = np.linalg.pinv(Sigma_oo)
                            Z_obs = row[observed_mask]
                            Z_mis_imputed = Sigma_mo @ Sigma_oo_inv @ Z_obs
                            Z_imputed[i, missing_mask] = Z_mis_imputed

            # M-step: Update Sigma
            self.Sigma = np.cov(Z_imputed.T)
            self.Sigma = self._nearest_positive_definite(self.Sigma)

            # Check convergence
            change = np.linalg.norm(Z_imputed - Z_old, 'fro') / np.linalg.norm(Z_old, 'fro')
            self.convergence_history.append(change)

            if self.verbose and iteration % 10 == 0:
                print(f"      Iteration {iteration}: change = {change:.6f}")

            if change < self.tol:
                if self.verbose:
                    print(f"      Converged at iteration {iteration}")
                break
    
    def _to_original_space(self, Z, marginal_params, X_original):
        """
        Transform latent values back to original space
        
        X[i,j] = F_j^(-1)(Φ(Z[i,j]))
        """
        n, p = Z.shape
        X_imputed = X_original.copy()
        
        for j in range(p):
            params = marginal_params[j]
            
            if params['type'] == 'empty':
                continue
            
            # Get missing mask from original data
            missing_mask = np.isnan(X_original[:, j])
            
            if not missing_mask.any():
                continue
            
            # Transform Z back to uniform
            uniform_values = norm.cdf(Z[missing_mask, j])
            
            # Clip to avoid boundary issues
            uniform_values = np.clip(uniform_values, 1e-10, 1 - 1e-10)
            
            # Transform uniform to original scale
            if params['type'] == 'continuous':
                # Use linear interpolation based on observed quantiles
                observed_values = params['values']
                n_obs = params['n_obs']
                
                # Compute empirical quantiles
                sorted_values = np.sort(observed_values)
                quantile_levels = np.arange(1, n_obs + 1) / (n_obs + 1)
                
                # Interpolate
                imputed_values = np.interp(
                    uniform_values,
                    quantile_levels,
                    sorted_values,
                    left=sorted_values[0],
                    right=sorted_values[-1]
                )
                
            else:  # discrete
                # Map to nearest observed value
                unique_values = params['unique_values']
                n_unique = len(unique_values)
                
                # Discretize uniform values
                bins = np.linspace(0, 1, n_unique + 1)
                indices = np.digitize(uniform_values, bins) - 1
                indices = np.clip(indices, 0, n_unique - 1)
                
                imputed_values = unique_values[indices]
            
            X_imputed[missing_mask, j] = imputed_values
        
        return X_imputed
    
    def _nearest_positive_definite(self, A):
        """
        Find the nearest positive definite matrix to A
        
        Using: Higham, N. (2002). Computing the nearest correlation matrix
        """
        B = (A + A.T) / 2
        
        # Eigenvalue decomposition
        eigval, eigvec = np.linalg.eigh(B)
        
        # Set negative eigenvalues to small positive value
        eigval[eigval < 1e-10] = 1e-10
        
        # Reconstruct matrix
        A_pd = eigvec @ np.diag(eigval) @ eigvec.T
        
        # Ensure diagonal is 1 (correlation matrix)
        D_inv = np.diag(1.0 / np.sqrt(np.diag(A_pd)))
        A_pd = D_inv @ A_pd @ D_inv
        
        return A_pd


# ========================================
# Wrapper Function
# ========================================

def impute_gc(df, max_iter=50, tol=1e-4, verbose=False):
    """
    High-level wrapper for GC imputation
    
    Args:
        df: DataFrame with missing values
        max_iter: Maximum EM iterations
        tol: Convergence tolerance
        verbose: Print progress
    
    Returns:
        df_imputed: DataFrame with imputed values
        stats: Dictionary with statistics
    """
    # 识别数值列（排除标识列）
    exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel']
    numeric_cols = [col for col in df.columns
                   if col not in exclude_cols and df[col].dtype in [np.float64, np.int64]]
    
    if len(numeric_cols) == 0:
        raise ValueError("No numeric columns found in dataframe")
    
    # 提取数值数据
    X = df[numeric_cols].values
    
    # 记录填充前的缺失值
    missing_before = np.isnan(X).sum()
    
    # 应用GC插补
    imputer = GaussianCopulaImputer(max_iter=max_iter, tol=tol, verbose=verbose)
    X_imputed = imputer.fit_transform(X)
    
    # 创建输出dataframe
    df_imputed = df.copy()
    df_imputed[numeric_cols] = X_imputed
    
    # 记录填充后的缺失值
    missing_after = df_imputed[numeric_cols].isna().sum().sum()
    
    stats = {
        'missing_before': missing_before,
        'missing_after': missing_after,
        'numeric_cols_count': len(numeric_cols),
        'filled_count': missing_before - missing_after,
        'n_iterations': len(imputer.convergence_history),
        'final_change': imputer.convergence_history[-1] if imputer.convergence_history else 0,
        'converged': len(imputer.convergence_history) < max_iter
    }
    
    return df_imputed, stats


# ========================================
# Main Function
# ========================================

def main():
    """主函数：批量GC插补，处理 train/test 数据集
    修复数据泄漏问题：test_set 使用 train_set 训练的 imputer
    """

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 日志文件
    log_file = os.path.join(OUTPUT_DIR, 'gc_imputation_log.txt')
    log = []

    print("="*80)
    print("Gaussian Copula Imputation for Sepsis Prediction (Fixed Data Leakage)")
    print("从 final_res 文件夹读取 train/test 数据集")
    print("修复：test_set 使用 train_set 训练的 imputer")
    print("="*80)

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
            exclude_cols = ['Patient_ID', 'Hour', 'SepsisLabel']
            numeric_cols = [col for col in train_df.columns
                           if col not in exclude_cols and train_df[col].dtype in [np.float64, np.int64]]

            # Record missing before
            missing_before = train_df[numeric_cols].isna().sum().sum()

            # 训练 GC imputer
            imputer = GaussianCopulaImputer(
                max_iter=MAX_ITER,
                tol=TOLERANCE,
                verbose=False
            )

            # Fit and transform train data
            X_train = train_df[numeric_cols].values
            X_train_imputed = imputer.fit_transform(X_train)

            # Create output dataframe
            train_imputed = train_df.copy()
            train_imputed[numeric_cols] = X_train_imputed

            # Record missing after
            missing_after = train_imputed[numeric_cols].isna().sum().sum()
            n_iterations = len(imputer.convergence_history)
            converged = n_iterations < MAX_ITER

            # Print statistics
            print(f"    Missing before: {missing_before}")
            print(f"    Missing after: {missing_after}")
            print(f"    Filled count: {missing_before - missing_after}")
            print(f"    Iterations: {n_iterations}")
            print(f"    Converged: {converged}")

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
            log.append(f"    Iterations: {n_iterations}")
            log.append(f"    Converged: {converged}")

            # Save file
            train_output = f"{dataset_name}_train_set_gc.csv"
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
            X_test = test_df[numeric_cols].values
            X_test_imputed = imputer.transform(X_test)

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
            test_output = f"{dataset_name}_test_set_gc.csv"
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
    np.random.seed(RANDOM_SEED)
    main()

