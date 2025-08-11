import numpy as np

def soft_threshold(rho, lam):
    """soft threshold function
    Args:
        rho: input value (can be scalar or numpy array)
        lam: threshold value (non-negative)
    Returns:
        Soft-thresholded value (same shape as rho)
    """
    return np.sign(rho) * np.maximum(0.0, np.abs(rho) - lam)

def lasso_coordinate_descent(X, y, lam, num_iter=10000, tol=1e-4):
    """coordinate descent method to solve (1/2n)||y - Xβ||² + λ||β||₁
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        lam: regularization parameter
        num_iter: maximum iteration number
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    col_norm = (X ** 2).sum(axis=0) / n       # (1/n)‖X_j‖²
    
    for _ in range(num_iter):
        beta_old = beta.copy()      
        for j in range(p):
            r_j = y - X @ beta + X[:, j] * beta[j]
            rho = (X[:, j] @ r_j) / n          # (1/n) X_jᵀ r_j

            beta[j] = soft_threshold(rho, lam) / col_norm[j]
        
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def ista(X, y, lambda_, num_iterations=1000, step_size=None, tol=1e-4):
    """Iterative Shrinkage-Thresholding Algorithm
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        lambda_: regularization parameter
        num_iterations: iteration number
        step_size: step size (if None then auto compute)
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # if no step size provided, calculate reciprocal of Lipschitz constant
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n  # maximum eigenvalue / n
        step_size = 1.0 / L
    
    for iteration in range(num_iterations):
        beta_old = beta.copy()
        residual = y - X @ beta
        gradient = -2 * X.T @ residual / n
        
        beta = soft_threshold(beta - step_size * gradient, lambda_ * step_size)
        
        # check convergence
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def fista(X, y, lambda_, num_iterations=1000, step_size=None, tol=1e-4):
    """Fast Iterative Shrinkage-Thresholding Algorithm
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        lambda_: regularization parameter
        num_iterations: iteration number
        step_size: step size (if None then auto compute)
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)  
    y_prev = np.copy(beta) 
    t = 1  # momentum parameter
    
    # if no step size provided, then calculate reciprocal of Lipschitz constant
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n  # maximum eigenvalue / n
        step_size = 1.0 / L
    
    for iteration in range(num_iterations):
        beta_old = beta.copy()
        residual = X @ y_prev - y
        gradient = X.T @ residual / n
        
        beta_new = soft_threshold(y_prev - step_size * gradient, lambda_ * step_size)
        
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y_new = beta_new + (t - 1) / t_new * (beta_new - beta)
        
        beta, y_prev, t = beta_new, y_new, t_new
        
        # check convergence
        if np.max(np.abs(beta - beta_old)) < tol:
            break
        
    return beta

def weighted_lasso_coordinate_descent(X, y, weights, lam, num_iter=10000, tol=1e-4):
    """weighted coordinate descent to solve (1/2n)||y - Xβ||² + λ∑(w_j|β_j|)
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        weights: feature weight vector (p x 1), bigger weight means stronger penalty
        lam: regularization parameter
        num_iter: maximum iteration number
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # make sure weights are positive numbers
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"weight vector length ({len(weights)}) must equal feature number ({p})")
    
    # pre-compute squared norm for each column
    col_norm = (X ** 2).sum(axis=0) / n
    
    for iteration in range(num_iter):
        beta_old = beta.copy()
        
        for j in range(p):
            r_j = y - X @ beta + X[:, j] * beta[j]
            rho = (X[:, j] @ r_j) / n
            
            # weighted soft threshold: use weights[j] * lam as threshold
            weighted_threshold = weights[j] * lam
            beta[j] = soft_threshold(rho, weighted_threshold) / col_norm[j]
        
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def weighted_ista(X, y, weights, lambda_, num_iterations=1000, step_size=None, tol=1e-4):
    """Weighted ISTA method - weighted iterative shrinkage thresholding algorithm
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        weights: feature weight vector (p x 1)
        lambda_: regularization parameter
        num_iterations: iteration number
        step_size: step size (if None then auto compute)
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)
    
    # make sure weights are positive numbers
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"weight vector length ({len(weights)}) must equal feature number ({p})")
    
    # if no step size provided, calculate reciprocal of Lipschitz constant
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n  # maximum eigenvalue / n
        step_size = 1.0 / L
    
    for iteration in range(num_iterations):
        beta_old = beta.copy()
        residual = y - X @ beta
        gradient = -2 * X.T @ residual / n
        
        temp_beta = beta - step_size * gradient
        
        for j in range(p):
            weighted_threshold = weights[j] * lambda_ * step_size
            beta[j] = soft_threshold(temp_beta[j], weighted_threshold)
        
        # check convergence
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def weighted_fista(X, y, weights, lambda_, num_iterations=1000, step_size=None, tol=1e-4):
    """Weighted FISTA method - weighted fast iterative shrinkage thresholding algorithm
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        weights: feature weight vector (p x 1)
        lambda_: regularization parameter
        num_iterations: iteration number
        step_size: step size (if None then auto compute)
        tol: convergence tolerance
    Returns:
        beta: regression coefficients (p x 1)
    """
    n, p = X.shape
    beta = np.zeros(p)
    y_prev = np.copy(beta)
    t = 1
    
    # make sure weights are positive numbers
    weights = np.abs(weights)
    if len(weights) != p:
        raise ValueError(f"weight vector length ({len(weights)}) must equal feature number ({p})")
    
    if step_size is None:
        L = np.linalg.norm(X.T @ X, 2) / n
        step_size = 1.0 / L
    
    for iteration in range(num_iterations):
        beta_old = beta.copy()
        residual = X @ y_prev - y
        gradient = X.T @ residual / n

        temp_beta = y_prev - step_size * gradient
        

        beta_new = np.zeros(p)
        for j in range(p):
            weighted_threshold = weights[j] * lambda_ * step_size
            beta_new[j] = soft_threshold(temp_beta[j], weighted_threshold)
        
        # Nesterov momentum update
        t_new = (1 + np.sqrt(1 + 4 * t**2)) / 2
        y_new = beta_new + (t - 1) / t_new * (beta_new - beta)
        
        # update variables
        beta, y_prev, t = beta_new, y_new, t_new
        
        # check convergence
        if np.max(np.abs(beta - beta_old)) < tol:
            break
    
    return beta

def calculate_adaptive_weights(data_X, target_y, weight_method='variance', ridge_alpha_param=1.0):
    """compute adaptive weights for weighted Lasso regression
    Args:
        data_X: design matrix (n x p)
        target_y: response variable (n x 1)
        weight_method: weight calculation method
            - 'variance': based on reciprocal of feature variance
            - 'correlation': based on reciprocal of correlation with target variable
            - 'ridge': based on reciprocal of ridge regression coefficients
            - 'information': based on information gain weights
            - 'stability': based on feature stability weights
        ridge_alpha_param: ridge regression regularization parameter (only used when weight_method='ridge')
    Returns:
        weight_vector: weight vector (p x 1)
    """
    sample_num, feature_num = data_X.shape
    
    if weight_method == 'variance':
        # comprehensive weights based on feature variance and signal-to-noise ratio
        feature_variances = np.var(data_X, axis=0)
        correlation_values = np.abs(np.corrcoef(data_X.T, target_y)[:-1, -1])
        snr_values = correlation_values / (np.sqrt(feature_variances) + 1e-8)
        weight_vector = 1.0 / (snr_values + 1e-8)
        
    elif weight_method == 'correlation':
        # based on conditional correlation, avoid multicollinearity effect
        correlation_values = np.abs(np.corrcoef(data_X.T, target_y)[:-1, -1])
        X_correlation_matrix = np.abs(np.corrcoef(data_X.T))
        np.fill_diagonal(X_correlation_matrix, 0) 
        multicollinearity_scores = np.mean(X_correlation_matrix, axis=1)
        adjusted_correlation = correlation_values / (1 + multicollinearity_scores)
        weight_vector = 1.0 / (adjusted_correlation + 1e-8)
        
    elif weight_method == 'ridge':
        # based on ridge regression coefficients: features with large coefficients get small weights
        from sklearn.linear_model import Ridge
        ridge_model = Ridge(alpha=ridge_alpha_param)
        ridge_model.fit(data_X, target_y)
        ridge_coefficient_values = np.abs(ridge_model.coef_)
        weight_vector = 1.0 / (ridge_coefficient_values + 1e-8)
                
    elif weight_method == 'information':
        #  weights based on mutual information
        from sklearn.feature_selection import mutual_info_regression
        mutual_info_scores = mutual_info_regression(data_X, target_y, random_state=42)
        weight_vector = 1.0 / (mutual_info_scores + 1e-8)
        
    elif weight_method == 'stability':
        # weights based on Bootstrap stability
        from sklearn.utils import resample
        
        bootstrap_num = 50
        feature_stability_scores = np.zeros(feature_num)
        
        for bootstrap_idx in range(bootstrap_num):
            # Bootstrap sampling
            X_bootstrap, y_bootstrap = resample(data_X, target_y, random_state=bootstrap_idx)
            
            try:
                from sklearn.linear_model import Lasso
                lasso_bootstrap = Lasso(alpha=0.01, max_iter=1000)
                lasso_bootstrap.fit(X_bootstrap, y_bootstrap)
                selected_features = np.abs(lasso_bootstrap.coef_) > 1e-6
                feature_stability_scores += selected_features.astype(int)
            except:
                continue
        stability_ratios = feature_stability_scores / bootstrap_num
        weight_vector = 1.0 / (stability_ratios + 1e-8)
        
    else:
        raise ValueError(f"unknown weight calculation method: {weight_method}")
    
    # normalize weights so that mean value is 1
    weight_vector = weight_vector / np.mean(weight_vector)
    
    print(f"using method '{weight_method}' calculated weights: {weight_vector[:5]}... (first 5 features)")
    return weight_vector

def sklearn_lasso_method(data_X, target_y, lambda_param):
    """use sklearn Lasso implementation
    Args:
        data_X: design matrix (n x p)
        target_y: response variable (n x 1)
        lambda_param: regularization parameter
    Returns:
        coef_: regression coefficients (p x 1)
    """
    import sklearn.linear_model
    sklearn_lasso = sklearn.linear_model.Lasso(alpha=lambda_param, max_iter=1000)
    sklearn_lasso.fit(data_X, target_y)

    return sklearn_lasso.coef_

