import numpy as np

def soft_threshold(rho, lam):
    """软阈值"""
    return np.sign(rho) * np.maximum(0.0, np.abs(rho) - lam)

def lasso_coordinate_descent(X, y, lam, num_iter=10000, tol=1e-4):
    """
    坐标下降求解 (1/2n)||y - Xβ||² + λ||β||₁
    假设 y 已减去均值（或不关心截距）；X 未必标准化
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # 预先计算每列的平方范数，节省循环内重复工作
    col_norm = (X ** 2).sum(axis=0) / n       # (1/n)‖X_j‖²
    
    for _ in range(num_iter):
        beta_old = beta.copy()
        
        for j in range(p):
            # 当前列剔除后的残差
            r_j = y - X @ beta + X[:, j] * beta[j]
            rho = (X[:, j] @ r_j) / n          # (1/n) X_jᵀ r_j
            
            # 一维闭式更新 + 软阈值
            beta[j] = soft_threshold(rho, lam) / col_norm[j]
        
        # 收敛判停
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def ista(X, y, lambda_, num_iterations=1000, step_size=0.01):
    """迭代收缩阈值法（ISTA）"""
    n, p = X.shape
    beta = np.zeros(p)  # 初始化回归系数
    for _ in range(num_iterations):
        # 计算梯度
        residual = y - X @ beta
        gradient = -2 * X.T @ residual / n
        
        # 更新回归系数
        beta = soft_threshold(beta - step_size * gradient, lambda_ * step_size)
    return beta

def fista(X, y, lambda_, num_iterations=1000, step_size=None):
    """快速迭代收缩阈值法（FISTA）"""
    n, p = X.shape
    beta = np.zeros(p)  # 初始化回归系数
    y_prev = np.copy(beta)  # 初始化动量项
    t = 1  # 动量参数
    
    # 如果没有提供步长，则计算 Lipschitz 常数的倒数
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n  # 最大特征值 / n
        step_size = 1.0 / L
    
    for _ in range(num_iterations):
        # 计算梯度（使用动量项 y_prev）
        residual = X @ y_prev - y
        gradient = X.T @ residual / n
        
        # 更新回归系数（软阈值）
        beta_new = soft_threshold(y_prev - step_size * gradient, lambda_ * step_size)
        
        # 更新动量项（Nesterov 加速）
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y_new = beta_new + (t - 1) / t_new * (beta_new - beta)
        
        # 更新 beta, y_prev, t
        beta, y_prev, t = beta_new, y_new, t_new
        
    return beta

def weighted_lasso_coordinate_descent(X, y, weights, lam, num_iter=10000, tol=1e-4):
    """
    加权坐标下降求解 (1/2n)||y - Xβ||² + λ∑(w_j|β_j|)
    其中 weights 是每个特征的权重向量
    
    参数:
    X: 设计矩阵 (n x p)
    y: 响应变量 (n x 1)
    weights: 特征权重向量 (p x 1)，权重越大惩罚越强
    lam: 正则化参数
    num_iter: 最大迭代次数
    tol: 收敛容忍度
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # 确保权重为正数
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"权重向量长度 ({len(weights)}) 必须等于特征数量 ({p})")
    
    # 预先计算每列的平方范数
    col_norm = (X ** 2).sum(axis=0) / n
    
    for iteration in range(num_iter):
        beta_old = beta.copy()
        
        for j in range(p):
            # 当前列剔除后的残差
            r_j = y - X @ beta + X[:, j] * beta[j]
            rho = (X[:, j] @ r_j) / n
            
            # 加权软阈值：使用 weights[j] * lam 作为阈值
            weighted_threshold = weights[j] * lam
            beta[j] = soft_threshold(rho, weighted_threshold) / col_norm[j]
        
        # 收敛判停
        if np.max(np.abs(beta - beta_old)) < tol:
            print(f"加权坐标下降在第 {iteration+1} 次迭代后收敛")
            break
    
    return beta

def weighted_ista(X, y, weights, lambda_, num_iterations=1000, step_size=0.01):
    """
    加权迭代收缩阈值法（Weighted ISTA）
    目标函数: (1/2n)||y - Xβ||² + λ∑(w_j|β_j|)
    
    参数:
    X: 设计矩阵 (n x p)
    y: 响应变量 (n x 1)
    weights: 特征权重向量 (p x 1)
    lambda_: 正则化参数
    num_iterations: 迭代次数
    step_size: 步长
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # 确保权重为正数
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"权重向量长度 ({len(weights)}) 必须等于特征数量 ({p})")
    
    for iteration in range(num_iterations):
        # 计算梯度（损失函数对β的导数）
        residual = y - X @ beta
        gradient = -2 * X.T @ residual / n
        
        # 梯度步
        temp_beta = beta - step_size * gradient
        
        # 对每个分量应用加权软阈值
        for j in range(p):
            weighted_threshold = weights[j] * lambda_ * step_size
            beta[j] = soft_threshold(temp_beta[j], weighted_threshold)
    
    return beta

def weighted_fista(X, y, weights, lambda_, num_iterations=1000, step_size=None):
    """
    加权快速迭代收缩阈值法（Weighted FISTA）
    目标函数: (1/2n)||y - Xβ||² + λ∑(w_j|β_j|)
    
    参数:
    X: 设计矩阵 (n x p)
    y: 响应变量 (n x 1)
    weights: 特征权重向量 (p x 1)
    lambda_: 正则化参数
    num_iterations: 迭代次数
    step_size: 步长（如果为None则自动计算）
    """
    n, p = X.shape
    beta = np.zeros(p)
    y_prev = np.copy(beta)
    t = 1
    
    # 确保权重为正数
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"权重向量长度 ({len(weights)}) 必须等于特征数量 ({p})")
    
    # 自动计算步长
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n
        step_size = 1.0 / L
    
    for iteration in range(num_iterations):
        # 计算梯度（使用动量项 y_prev）
        residual = X @ y_prev - y
        gradient = X.T @ residual / n
        
        # 梯度步
        temp_beta = y_prev - step_size * gradient
        
        # 对每个分量应用加权软阈值
        beta_new = np.zeros(p)
        for j in range(p):
            weighted_threshold = weights[j] * lambda_ * step_size
            beta_new[j] = soft_threshold(temp_beta[j], weighted_threshold)
        
        # Nesterov 动量更新
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y_new = beta_new + (t - 1) / t_new * (beta_new - beta)
        
        # 更新变量
        beta, y_prev, t = beta_new, y_new, t_new
    
    return beta

def adaptive_weights(X, y, method='variance', ridge_alpha=1.0):
    """
    计算自适应权重，用于加权Lasso回归
    
    参数:
    X: 设计矩阵 (n x p)
    y: 响应变量 (n x 1)
    method: 权重计算方法
        - 'variance': 基于特征方差的倒数
        - 'correlation': 基于与目标变量相关性的倒数
        - 'ridge': 基于岭回归系数的倒数
        - 'noise_adaptive': 基于噪声自适应权重
        - 'information': 基于信息增益的权重
        - 'stability': 基于特征稳定性的权重
        - 'uniform': 均匀权重
    ridge_alpha: 岭回归的正则化参数（仅在method='ridge'时使用）
    
    返回:
    weights: 权重向量 (p x 1)
    """
    n, p = X.shape
    
    if method == 'variance':
        # 改进：基于特征方差和信噪比的综合权重
        variances = np.var(X, axis=0)
        # 计算每个特征与目标的相关性作为信号强度
        correlations = np.abs(np.corrcoef(X.T, y)[:-1, -1])
        # 信噪比：相关性/方差，高信噪比的特征权重小（惩罚轻）
        snr = correlations / (np.sqrt(variances) + 1e-8)
        weights = 1.0 / (snr + 1e-8)
        
    elif method == 'correlation':
        # 改进：基于条件相关性，避免多重共线性影响
        correlations = np.abs(np.corrcoef(X.T, y)[:-1, -1])
        # 计算特征间的平均相关性（多重共线性指标）
        X_corr = np.abs(np.corrcoef(X.T))
        np.fill_diagonal(X_corr, 0)  # 移除对角线
        multicollinearity = np.mean(X_corr, axis=1)
        
        # 综合考虑与目标的相关性和多重共线性
        adjusted_correlation = correlations / (1 + multicollinearity)
        weights = 1.0 / (adjusted_correlation + 1e-8)
        
    elif method == 'ridge':
        # 基于岭回归系数：系数大的特征权重小
        from sklearn.linear_model import Ridge
        ridge = Ridge(alpha=ridge_alpha)
        ridge.fit(X, y)
        ridge_coefs = np.abs(ridge.coef_)
        weights = 1.0 / (ridge_coefs + 1e-8)
                
    elif method == 'information':
        # 新方法：基于互信息的权重
        from sklearn.feature_selection import mutual_info_regression
        
        # 计算每个特征与目标变量的互信息
        mi_scores = mutual_info_regression(X, y, random_state=42)
        # 互信息高的特征权重小（惩罚轻）
        weights = 1.0 / (mi_scores + 1e-8)
        
    elif method == 'stability':
        # 新方法：基于Bootstrap稳定性的权重
        from sklearn.utils import resample
        
        n_bootstrap = 50
        feature_stability = np.zeros(p)
        
        for i in range(n_bootstrap):
            # Bootstrap采样
            X_boot, y_boot = resample(X, y, random_state=i)
            
            # 在Bootstrap样本上训练简单Lasso
            try:
                from sklearn.linear_model import Lasso
                lasso_boot = Lasso(alpha=0.01, max_iter=1000)
                lasso_boot.fit(X_boot, y_boot)
                # 记录非零系数
                selected = np.abs(lasso_boot.coef_) > 1e-6
                feature_stability += selected.astype(int)
            except:
                continue
        
        # 稳定性低的特征权重大（更强惩罚）
        stability_scores = feature_stability / n_bootstrap
        weights = 1.0 / (stability_scores + 1e-8)
        
    else:
        raise ValueError(f"未知的权重计算方法: {method}")
    
    # 标准化权重使其平均值为1
    weights = weights / np.mean(weights)
    
    print(f"使用方法 '{method}' 计算的权重: {weights[:5]}... (前5个特征)")
    return weights

def skrlearn_lasso(X, y, lam):
    import sklearn.linear_model
    """使用 sklearn 的 Lasso 实现"""
    lasso = sklearn.linear_model.Lasso(alpha=lam, max_iter=1000)
    lasso.fit(X, y)

    return lasso.coef_

