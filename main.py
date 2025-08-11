import numpy as np
import matplotlib.pyplot as plt
import time
from sklearn.metrics import mean_squared_error, r2_score
from algorithm import (
    lasso_coordinate_descent, ista, fista, sklearn_lasso_method,
    weighted_lasso_coordinate_descent, weighted_ista, weighted_fista,
    calculate_adaptive_weights
)
from dataset import HeteroscedasticDataGenerator, create_comparison_datasets


def compare_algorithms(X, y, lambda_list, true_beta=None, noise_std=None):
    """compare weighted vs regular lasso methods
    Args:
        X: design matrix (n x p)
        y: response variable (n x 1)
        lambda_list: list of regularization parameters
        true_beta: true coefficients (optional, for computing error)
        noise_std: noise standard deviation (optional, for adaptive weights)
    Returns:
        algorithm_results: dictionary containing all algorithm results
    """
    # compute adaptive weights
    weights_variance_based = calculate_adaptive_weights(X, y, weight_method='variance')
    weights_correlation_based = calculate_adaptive_weights(X, y, weight_method='correlation')
    weights_ridge_based = calculate_adaptive_weights(X, y, weight_method='ridge')
    weights_info_based = calculate_adaptive_weights(X, y, weight_method='information')
    weights_stability_based = calculate_adaptive_weights(X, y, weight_method='stability')
    
    # here can add new algorithms
    algorithm_dict = {
        'Regular-CD': lambda X, y, lam: lasso_coordinate_descent(X, y, lam),
        'Regular-ISTA': lambda X, y, lam: ista(X, y, lam),
        'Regular-FISTA': lambda X, y, lam: fista(X, y, lam),
        'Regular-SKL': lambda X, y, lam: sklearn_lasso_method(X, y, lam),
        'Weighted-CD-Var': lambda X, y, lam: weighted_lasso_coordinate_descent(X, y, weights_variance_based, lam),
        'Weighted-ISTA-Var': lambda X, y, lam: weighted_ista(X, y, weights_variance_based, lam),
        'Weighted-FISTA-Var': lambda X, y, lam: weighted_fista(X, y, weights_variance_based, lam),
        'Weighted-CD-Corr': lambda X, y, lam: weighted_lasso_coordinate_descent(X, y, weights_correlation_based, lam),
        'Weighted-CD-Ridge': lambda X, y, lam: weighted_lasso_coordinate_descent(X, y, weights_ridge_based, lam),
        'Weighted-CD-Info': lambda X, y, lam: weighted_lasso_coordinate_descent(X, y, weights_info_based, lam),
        'Weighted-CD-Stability': lambda X, y, lam: weighted_lasso_coordinate_descent(X, y, weights_stability_based, lam)
    } 
        
    algorithm_results = {}
    
    for algorithm_name, algorithm_function in algorithm_dict.items():
        print(f"running {algorithm_name}...")
        algorithm_results[algorithm_name] = {
            'lambda_value_list': [],
            'coefficient_results': [],
            'mse_results': [],
            'r2_results': [],
            'time_results': [],
            'beta_error_results': [] if true_beta is not None else None
        }
        
        for lambda_val in lambda_list:
            start_time_val = time.time()
            
            if algorithm_name == 'Regular-SKL':
                from sklearn.linear_model import Lasso
                sklearn_lasso = Lasso(alpha=lambda_val, max_iter=1000)
                sklearn_lasso.fit(X, y)
                beta_predicted = sklearn_lasso.coef_
            else:
                beta_predicted = algorithm_function(X, y, lambda_val)
            
            end_time_val = time.time()
            
            y_predicted = X @ beta_predicted
            mse_value = mean_squared_error(y, y_predicted)
            r2_value = r2_score(y, y_predicted)
            
            algorithm_results[algorithm_name]['lambda_value_list'].append(lambda_val)
            algorithm_results[algorithm_name]['coefficient_results'].append(beta_predicted.copy())
            algorithm_results[algorithm_name]['mse_results'].append(mse_value)
            algorithm_results[algorithm_name]['r2_results'].append(r2_value)
            algorithm_results[algorithm_name]['time_results'].append(end_time_val - start_time_val)
            
            if true_beta is not None:
                beta_error_val = np.linalg.norm(beta_predicted - true_beta)
                algorithm_results[algorithm_name]['beta_error_results'].append(beta_error_val)
            
            print(f"  λ={lambda_val:.4f}: MSE={mse_value:.4f}, R²={r2_value:.4f}, time={end_time_val-start_time_val:.4f}s")
    
    return algorithm_results


def plot_results(results, true_beta=None, lambda_values=None, dataset_name="Dataset"):
    """plot comparison results for dataset
    Args:
        results: algorithm results dictionary
        true_beta: true coefficients (optional)
        lambda_values: regularization parameter values (optional)
        dataset_name: dataset name for plot titles
    """
    import os
    
    fig_dir = "fig"
    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)
    
    plt.rcParams.update({'font.size': 12})
    
    regular_algorithms = {k: v for k, v in results.items() if not k.startswith('Weighted-')}
    weighted_algorithms = {k: v for k, v in results.items() if k.startswith('Weighted-')}
    
    fig1, axes1 = plt.subplots(2, 2, figsize=(14.4, 11.2))
    fig1.suptitle(f'Performance Comparison: Weighted vs Regular Lasso\nDataset: {dataset_name.upper()}', 
                  fontsize=18, fontweight='bold', y=0.98)
    
    # 1. MSE vs Lambda
    ax = axes1[0, 0]
    for i, (alg_name, data) in enumerate(regular_algorithms.items()):
        jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
        lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
        ax.plot(lambda_jittered, data['mse_results'], marker='o', label=alg_name, linewidth=3, linestyle='--', markersize=8)
    for i, (alg_name, data) in enumerate(weighted_algorithms.items()):
        jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
        lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
        ax.plot(lambda_jittered, data['mse_results'], marker='s', label=alg_name, linewidth=3, linestyle='-', markersize=8)
    ax.set_xlabel('Lambda', fontsize=14)
    ax.set_ylabel('MSE', fontsize=14)
    ax.set_title('MSE vs Lambda', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    
    # 2. R² vs Lambda
    ax = axes1[0, 1]
    for i, (alg_name, data) in enumerate(regular_algorithms.items()):
        jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
        lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
        ax.plot(lambda_jittered, data['r2_results'], marker='o', label=alg_name, linewidth=3, linestyle='--', markersize=8)
    for i, (alg_name, data) in enumerate(weighted_algorithms.items()):
        jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
        lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
        ax.plot(lambda_jittered, data['r2_results'], marker='s', label=alg_name, linewidth=3, linestyle='-', markersize=8)
    ax.set_xlabel('Lambda', fontsize=14)
    ax.set_ylabel('R²', fontsize=14)
    ax.set_title('R² vs Lambda', fontsize=14, fontweight='bold')
    ax.set_xscale('log')
    ax.legend(fontsize=10, loc='best')
    ax.grid(True, alpha=0.3)
    ax.tick_params(labelsize=12)
    
    # 3. coefficient error
    ax = axes1[1, 0]
    if true_beta is not None:
        for i, (alg_name, data) in enumerate(regular_algorithms.items()):
            if data['beta_error_results'] is not None:
                jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
                lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
                ax.plot(lambda_jittered, data['beta_error_results'], marker='o', label=alg_name, linewidth=3, linestyle='--', markersize=8)
        for i, (alg_name, data) in enumerate(weighted_algorithms.items()):
            if data['beta_error_results'] is not None:
                jitter = np.random.normal(0, 0.01, len(data['lambda_value_list']))
                lambda_jittered = np.array(data['lambda_value_list']) * (1 + jitter)
                ax.plot(lambda_jittered, data['beta_error_results'], marker='s', label=alg_name, linewidth=3, linestyle='-', markersize=8)
        ax.set_xlabel('Lambda', fontsize=14)
        ax.set_ylabel('||β_pred - β_true||₂', fontsize=14)
        ax.set_title('Coefficient Error', fontsize=14, fontweight='bold')
        ax.set_xscale('log')
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=12)
    else:
        ax.text(0.5, 0.5, 'No true coefficients available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Coefficient Error (N/A)', fontsize=14, fontweight='bold')
    
    # 4. runtime comparison
    ax = axes1[1, 1]
    alg_names = list(results.keys())
    avg_times = [np.mean(results[name]['time_results']) for name in alg_names]
    colors = ['lightblue' if not name.startswith('Weighted-') else 'lightcoral' for name in alg_names]
    bars = ax.bar(range(len(alg_names)), avg_times, color=colors)
    ax.set_ylabel('Runtime (s)', fontsize=14)
    ax.set_title('Runtime Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(alg_names)))
    ax.set_xticklabels(alg_names, rotation=45, ha='right', fontsize=10)
    ax.tick_params(labelsize=12)
    
    for bar, time_val in zip(bars, avg_times):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{time_val:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    performance_filename = f'performance_comparison_{dataset_name}.png'
    fig1.savefig(os.path.join(fig_dir, performance_filename), dpi=300, bbox_inches='tight')
    plt.show()
    
    fig2, axes2 = plt.subplots(2, 2, figsize=(14.4, 11.2))
    fig2.suptitle(f'Analysis Comparison: Weighted vs Regular Lasso\nDataset: {dataset_name.upper()}', 
                  fontsize=18, fontweight='bold', y=0.98)
    
    # 1. best MSE comparison
    ax = axes2[0, 0]
    best_mse = {}
    for alg_name, data in results.items():
        best_mse[alg_name] = np.min(data['mse_results'])
    
    alg_names = list(best_mse.keys())
    mse_values = list(best_mse.values())
    colors = ['lightblue' if not name.startswith('Weighted-') else 'lightcoral' for name in alg_names]
    bars = ax.bar(range(len(alg_names)), mse_values, color=colors)
    ax.set_ylabel('Best MSE', fontsize=14)
    ax.set_title('Best MSE Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(range(len(alg_names)))
    ax.set_xticklabels(alg_names, rotation=45, ha='right', fontsize=10)
    ax.tick_params(labelsize=12)
    
    for bar, mse_val in zip(bars, mse_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mse_val:.3f}',
                ha='center', va='bottom', fontsize=9)
    
    # 2. weight type effect comparison
    ax = axes2[0, 1]
    weight_types = ['Var', 'Corr', 'Ridge']
    if any('FeatNoise' in name for name in weighted_algorithms.keys()):
        weight_types.append('FeatNoise')
    
    weight_mse = []
    for weight_type in weight_types:
        matching_algs = [name for name in weighted_algorithms.keys() if weight_type in name]
        if matching_algs:
            best_mse_for_type = min([np.min(weighted_algorithms[name]['mse_results']) for name in matching_algs])
            weight_mse.append(best_mse_for_type)
        else:
            weight_mse.append(np.nan)
    
    valid_indices = [i for i, mse in enumerate(weight_mse) if not np.isnan(mse)]
    valid_types = [weight_types[i] for i in valid_indices]
    valid_mse = [weight_mse[i] for i in valid_indices]
    
    bars = ax.bar(valid_types, valid_mse, color='lightcoral')
    ax.set_ylabel('Best MSE', fontsize=14)
    ax.set_title('Weight Type Effect', fontsize=14, fontweight='bold')
    ax.tick_params(axis='x', rotation=0, labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    
    for bar, mse_val in zip(bars, valid_mse):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{mse_val:.3f}',
                ha='center', va='bottom', fontsize=11)
    
    # 3. coefficient path plot
    ax = axes2[1, 0]
    if lambda_values is not None and len(lambda_values) > 0 and true_beta is not None:
        mid_idx = len(lambda_values) // 2
        lambda_mid = lambda_values[mid_idx]
        
        x_pos = np.arange(len(true_beta))
        width = 0.15
        
        selected_algs = ['Regular-CD', 'Weighted-CD-Var', 'Weighted-CD-Corr']
        colors = ['blue', 'red', 'green']
        labels = ['Regular-CD', 'Weighted-Var', 'Weighted-Corr']
        
        for i, alg_name in enumerate(selected_algs):
            if alg_name in results and len(results[alg_name]['coefficient_results']) > mid_idx:
                coeffs = results[alg_name]['coefficient_results'][mid_idx]
                ax.bar(x_pos + i*width, coeffs, width, 
                      label=labels[i], 
                      alpha=0.8, color=colors[i])
        
        ax.bar(x_pos - width, true_beta, width, 
              label='True', alpha=0.8, color='black')
        
        ax.set_xlabel('Feature Index', fontsize=14)
        ax.set_ylabel('Coefficient', fontsize=14)
        ax.set_title(f'Coeff Comparison (λ={lambda_mid:.4f})', fontsize=14, fontweight='bold')
        ax.legend(fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=12)
    else:
        ax.text(0.5, 0.5, 'No coefficient comparison available', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Coefficient Comparison (N/A)', fontsize=14, fontweight='bold')
    
    # 4. relative improvement percentage
    ax = axes2[1, 1]
    if 'Regular-CD' in results:
        baseline_mse = np.min(results['Regular-CD']['mse_results'])
        improvements = {}
        
        for alg_name, data in weighted_algorithms.items():
            weighted_mse = np.min(data['mse_results'])
            improvement = (baseline_mse - weighted_mse) / baseline_mse * 100
            improvements[alg_name] = improvement
        
        alg_names = list(improvements.keys())
        improvement_values = list(improvements.values())
        colors = ['green' if imp > 0 else 'red' for imp in improvement_values]
        
        bars = ax.bar(range(len(alg_names)), improvement_values, color=colors)
        ax.set_ylabel('MSE Improvement (%)', fontsize=14)
        ax.set_title('Weighted vs Regular', fontsize=14, fontweight='bold')
        ax.set_xticks(range(len(alg_names)))
        ax.set_xticklabels(alg_names, rotation=45, ha='right', fontsize=10)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
        ax.tick_params(labelsize=12)
        
        for bar, imp_val in zip(bars, improvement_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height + (1 if height >= 0 else -1),
                    f'{imp_val:.1f}%',
                    ha='center', va='bottom' if height >= 0 else 'top', fontsize=10)
    else:
        ax.text(0.5, 0.5, 'No baseline for comparison', ha='center', va='center', transform=ax.transAxes)
        ax.set_title('Improvement Analysis (N/A)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    analysis_filename = f'analysis_comparison_{dataset_name}.png'
    fig2.savefig(os.path.join(fig_dir, analysis_filename), dpi=300, bbox_inches='tight')
    plt.show()


def print_summary(results, lambda_values, dataset_name):
    """print summary of algorithm comparison results
    Args:
        results: algorithm results dictionary
        lambda_values: regularization parameter values
        dataset_name: dataset name for summary title
    """
    print(f"\n{'='*80}")
    print(f"Dataset: {dataset_name.upper()} - Summary")
    print(f"{'='*80}")
    
    regular_algorithms = {k: v for k, v in results.items() if not k.startswith('Weighted-')}
    weighted_algorithms = {k: v for k, v in results.items() if k.startswith('Weighted-')}
    
    all_best_results = {}
    for alg_name, data in results.items():
        min_mse_idx = np.argmin(data['mse_results'])
        all_best_results[alg_name] = {
            'best_lambda': data['lambda_value_list'][min_mse_idx],
            'best_mse': data['mse_results'][min_mse_idx],
            'best_r2': data['r2_results'][min_mse_idx],
            'avg_time': np.mean(data['time_results'])
        }
    
    print(f"{'Algorithm':<15} {'Best λ':<12} {'Best MSE':<12} {'Best R²':<12} {'Avg Time(s)':<12}")
    print("-"*80)
    
    print("REGULAR LASSO ALGORITHMS:")
    for alg_name, metrics in all_best_results.items():
        if not alg_name.startswith('Weighted-'):
            print(f"{alg_name:<15} {metrics['best_lambda']:<12.4f} "
                  f"{metrics['best_mse']:<12.4f} {metrics['best_r2']:<12.4f} "
                  f"{metrics['avg_time']:<12.4f}")
    
    print("\nWEIGHTED LASSO ALGORITHMS:")
    for alg_name, metrics in all_best_results.items():
        if alg_name.startswith('Weighted-'):
            print(f"{alg_name:<15} {metrics['best_lambda']:<12.4f} "
                  f"{metrics['best_mse']:<12.4f} {metrics['best_r2']:<12.4f} "
                  f"{metrics['avg_time']:<12.4f}")
    
    if regular_algorithms and weighted_algorithms:
        print(f"\nIMPROVEMENT ANALYSIS FOR {dataset_name.upper()}:")
        print("-"*50)
        
        baseline_key = 'Regular-CD'
        if baseline_key in all_best_results:
            baseline_mse = all_best_results[baseline_key]['best_mse']
            
            print(f"Baseline (Regular-CD): MSE={baseline_mse:.4f}")
            print(f"{'Weighted Algorithm':<15} {'MSE Improv.':<12}")
            print("-"*30)
            
            for alg_name, metrics in all_best_results.items():
                if alg_name.startswith('Weighted-'):
                    mse_improvement = (baseline_mse - metrics['best_mse']) / baseline_mse * 100
                    print(f"{alg_name:<15} {mse_improvement:<12.2f}%")


def create_overall_plots(all_results, lambda_values):
    """create cross-dataset overall comparison plots
    Args:
        all_results: dictionary containing all experiment results
        lambda_values: regularization parameter values
    """
    import os
    
    fig_dir = "fig"
    if not os.path.exists(fig_dir):
        os.makedirs(fig_dir)
    
    plt.rcParams.update({'font.size': 12})
    
    dataset_abbreviations = {
        'heteroscedastic': 'HET',
        'mixed_distribution': 'MIX',
        'outlier_prone': 'OUT',
        'feature_dependent': 'FDN'
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12.8))
    fig.suptitle('Overall Comparison Across All Datasets', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. best MSE comparison across datasets
    ax = axes[0, 0]
    dataset_names = list(all_results.keys())
    dataset_abbrevs = [dataset_abbreviations.get(name, name[:3].upper()) for name in dataset_names]
    regular_mse = []
    weighted_mse = []
    
    for dataset_name, data in all_results.items():
        results = data['algorithm_results']
        
        if 'Regular-CD' in results:
            regular_best = np.min(results['Regular-CD']['mse_results'])
        else:
            regular_algos = [k for k in results.keys() if not k.startswith('Weighted-')]
            if regular_algos:
                regular_best = min([np.min(results[alg]['mse_results']) for alg in regular_algos])
            else:
                regular_best = np.nan
        
        weighted_algos = [k for k in results.keys() if k.startswith('Weighted-')]
        if weighted_algos:
            weighted_best = min([np.min(results[alg]['mse_results']) for alg in weighted_algos])
        else:
            weighted_best = np.nan
        
        regular_mse.append(regular_best)
        weighted_mse.append(weighted_best)
    
    x = np.arange(len(dataset_names))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, regular_mse, width, label='Regular Lasso', color='lightblue')
    bars2 = ax.bar(x + width/2, weighted_mse, width, label='Weighted Lasso', color='lightcoral')
    
    ax.set_ylabel('Best MSE', fontsize=14)
    ax.set_title('Best MSE Comparison Across Datasets', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_abbrevs, rotation=0, ha='center', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            if not np.isnan(height):
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.3f}',
                        ha='center', va='bottom', fontsize=10)
    
    # 2. improvement percentage comparison
    ax = axes[0, 1]
    improvements = []
    for i, (regular, weighted) in enumerate(zip(regular_mse, weighted_mse)):
        if not np.isnan(regular) and not np.isnan(weighted):
            improvement = (regular - weighted) / regular * 100
            improvements.append(improvement)
        else:
            improvements.append(0)
    
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    bars = ax.bar(dataset_abbrevs, improvements, color=colors)
    ax.set_ylabel('MSE Improvement (%)', fontsize=14)
    ax.set_title('Weighted vs Regular Improvement', fontsize=14, fontweight='bold')
    ax.set_xticklabels(dataset_abbrevs, rotation=0, ha='center', fontsize=12)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
    ax.grid(True, alpha=0.3)
    
    for bar, imp_val in zip(bars, improvements):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + (1 if height >= 0 else -1),
                f'{imp_val:.1f}%',
                ha='center', va='bottom' if height >= 0 else 'top', fontsize=11)
    
    # 3. runtime comparison
    ax = axes[1, 0]
    regular_times = []
    weighted_times = []
    
    for dataset_name, data in all_results.items():
        results = data['algorithm_results']
        
        regular_algos = [k for k in results.keys() if not k.startswith('Weighted-')]
        if regular_algos:
            regular_avg_time = np.mean([np.mean(results[alg]['time_results']) for alg in regular_algos])
        else:
            regular_avg_time = 0
        
        weighted_algos = [k for k in results.keys() if k.startswith('Weighted-')]
        if weighted_algos:
            weighted_avg_time = np.mean([np.mean(results[alg]['time_results']) for alg in weighted_algos])
        else:
            weighted_avg_time = 0
        
        regular_times.append(regular_avg_time)
        weighted_times.append(weighted_avg_time)
    
    x = np.arange(len(dataset_names))
    bars1 = ax.bar(x - width/2, regular_times, width, label='Regular Lasso', color='lightblue')
    bars2 = ax.bar(x + width/2, weighted_times, width, label='Weighted Lasso', color='lightcoral')
    
    ax.set_ylabel('Average Runtime (s)', fontsize=14)
    ax.set_title('Runtime Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(dataset_abbrevs, rotation=0, ha='center', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # 4. weight method effectiveness comparison
    ax = axes[1, 1]
    weight_methods = ['Var', 'Corr', 'Ridge']
    method_performance = {method: [] for method in weight_methods}
    
    for dataset_name, data in all_results.items():
        results = data['algorithm_results']
        
        for method in weight_methods:
            matching_algs = [name for name in results.keys() if f'Weighted-CD-{method}' in name or f'Weighted-ISTA-{method}' in name or f'Weighted-FISTA-{method}' in name]
            if matching_algs:
                best_mse = min([np.min(results[alg]['mse_results']) for alg in matching_algs])
                method_performance[method].append(best_mse)
            else:
                method_performance[method].append(np.nan)
    
    avg_performance = {}
    for method in weight_methods:
        valid_values = [x for x in method_performance[method] if not np.isnan(x)]
        if valid_values:
            avg_performance[method] = np.mean(valid_values)
        else:
            avg_performance[method] = np.nan
    
    methods = list(avg_performance.keys())
    values = list(avg_performance.values())
    valid_methods = [m for m, v in zip(methods, values) if not np.isnan(v)]
    valid_values = [v for v in values if not np.isnan(v)]
    
    if valid_methods:
        bars = ax.bar(valid_methods, valid_values, color='lightcoral')
        ax.set_ylabel('Average Best MSE', fontsize=14)
        ax.set_title('Weight Method Effectiveness', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        for bar, val in zip(bars, valid_values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val:.3f}',
                    ha='center', va='bottom', fontsize=11)
    
    plt.tight_layout()
    overall_filename = 'overall_comparison.png'
    fig.savefig(os.path.join(fig_dir, overall_filename), dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"\nOverall comparison saved: {fig_dir}/{overall_filename}")
    print("Dataset abbreviations:")
    for full_name, abbrev in zip(dataset_names, dataset_abbrevs):
        print(f"  {abbrev}: {full_name}")
    print()



def main():
    print("Starting experiment")
    print("="*50)
    
    # 1. create datasets
    print("1. Creating datasets")
    dataset_collection = create_comparison_datasets(sample_count=500, feature_count=15)
    print(f"   Created {len(dataset_collection)} datasets")
    
    lambda_value_list = np.logspace(-1, 1, 15)
    print(f"   Lambda range: {lambda_value_list[0]:.4f} to {lambda_value_list[-1]:.4f}")
    
    # 2. run experiments
    all_experiment_results = {}
    for dataset_name, (feature_matrix_X, target_y, dataset_info) in dataset_collection.items():
        print(f"\nProcessing: {dataset_name.upper()}")
        print(f"Dataset shape: X={feature_matrix_X.shape}, y={target_y.shape}")
        
        feature_noise_std_array = dataset_info.get('feature_noise_stds', None)
        algorithm_results = compare_algorithms(feature_matrix_X, target_y, lambda_value_list, 
                                                   dataset_info['true_beta_coeffs'], 
                                                   feature_noise_std_array)
        
        all_experiment_results[dataset_name] = {
            'algorithm_results': algorithm_results,
            'dataset_info': dataset_info,
            'feature_matrix_X': feature_matrix_X,
            'target_y': target_y
        }
        
        print(f"Plotting results for {dataset_name}...")
        plot_results(algorithm_results, dataset_info['true_beta_coeffs'], lambda_value_list, dataset_name)
        
        print(f"Results summary for {dataset_name}:")
        print_summary(algorithm_results, lambda_value_list, dataset_name)
    
    create_overall_plots(all_experiment_results, lambda_value_list)


if __name__ == "__main__":
    main()

