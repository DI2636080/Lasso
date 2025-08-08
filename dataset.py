import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import laplace, t, uniform
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional, Dict, Any
import os

class HeteroscedasticDataset:
    """
    生成具有异方差噪声的数据集，用于研究简单L1正则化在不同特征噪声方差不同时的局限性。
    
    该数据集旨在展示当不同特征具有不同的噪声分布和方差时，
    简单的L1正则化（LASSO）无法有效处理这种异质性的问题。
    """
    
    def __init__(self, 
                 n_samples: int = 1000, 
                 n_features: int = 20,
                 n_informative: int = 5,
                 noise_type: str = 'heteroscedastic',
                 random_state: Optional[int] = None):
        """
        初始化数据集生成器
        
        Args:
            n_samples: 样本数量
            n_features: 特征维度
            n_informative: 有用特征的数量
            noise_type: 噪声类型 ('heteroscedastic', 'mixed_distribution', 'outlier_prone')
            random_state: 随机种子
        """
        self.n_samples = n_samples
        self.n_features = n_features
        self.n_informative = n_informative
        self.noise_type = noise_type
        self.random_state = random_state
        
        if random_state is not None:
            np.random.seed(random_state)
    
    def _generate_base_features(self) -> np.ndarray:
        """生成基础特征矩阵"""
        # 生成相关性不同的特征
        X = np.random.randn(self.n_samples, self.n_features)
        
        # 添加一些特征间的相关性
        for i in range(1, min(5, self.n_features)):
            X[:, i] = 0.7 * X[:, 0] + 0.3 * X[:, i]
        
        return X
    
    def _generate_true_coefficients(self) -> np.ndarray:
        """生成真实系数，只有部分特征是有用的"""
        beta = np.zeros(self.n_features)
        
        # 设置有用特征的系数
        informative_indices = np.random.choice(
            self.n_features, 
            size=self.n_informative, 
            replace=False
        )
        
        # 给有用特征分配不同大小的系数
        beta[informative_indices] = np.random.uniform(-3, 3, size=self.n_informative)
        
        # 确保至少有一些显著的系数
        beta[informative_indices[:2]] = np.array([2.5, -2.0])
        
        self.true_beta = beta
        self.informative_features = informative_indices
        
        return beta
    
    def _add_heteroscedastic_noise(self, y_clean: np.ndarray, X: np.ndarray) -> np.ndarray:
        """添加异方差噪声，更突出特征间的噪声差异"""
        noise = np.zeros(self.n_samples)
        
        if self.noise_type == 'heteroscedastic':
            # 基于特征值的异方差噪声，差异更明显但保持合理信噪比
            for i in range(self.n_samples):
                # 基于多个特征的组合决定噪声方差
                feature_indicator = X[i, 0] + 0.5 * X[i, 1] - 0.3 * X[i, 2]
                
                if feature_indicator < -1.5:
                    noise_std = 0.1   # 低噪声区域
                elif feature_indicator < -0.5:
                    noise_std = 0.3   # 较低噪声区域
                elif feature_indicator < 0.5:
                    noise_std = 0.6   # 中等噪声区域
                elif feature_indicator < 1.5:
                    noise_std = 1.0   # 较高噪声区域
                else:
                    noise_std = 1.5   # 高噪声区域
                
                noise[i] = np.random.normal(0, noise_std)
        
        elif self.noise_type == 'mixed_distribution':
            # 不同特征区域使用不同分布，差异更大
            for i in range(self.n_samples):
                region = int((X[i, 0] + 2) * self.n_samples / 4) % 3
                
                if region == 0:
                    # 低噪声高斯分布
                    noise[i] = np.random.normal(0, 0.1)
                elif region == 1:
                    # 中等噪声拉普拉斯分布
                    noise[i] = np.random.laplace(-1, 0)
                else:
                    # 高噪声重尾分布
                    noise[i] = np.random.standard_t(2) 
        
        elif self.noise_type == 'outlier_prone':
            # 特征依赖的异常值，更系统性
            base_noise = np.random.normal(0, 0.15, self.n_samples)
            
            # 基于特征值系统性地添加异常值
            outlier_prob = 1 / (1 + np.exp(-2 * (X[:, 0] + X[:, 1])))  # Sigmoid 函数
            outlier_mask = np.random.random(self.n_samples) < outlier_prob * 0.3
            
            # 异常值的大小也与特征相关
            outlier_magnitude = 3.0 + 2.0 * np.abs(X[outlier_mask, 0])
            base_noise[outlier_mask] += np.random.normal(0, outlier_magnitude)
            
            noise = base_noise
        
        elif self.noise_type == 'feature_dependent':
            # 新增：每个特征都有不同的噪声特性
            noise = np.zeros(self.n_samples)
            
            for j in range(min(5, self.n_features)):  # 前5个特征
                feature_noise_std = 0.1 + 0.3 * j  # 噪声标准差递增
                feature_weight = np.abs(X[:, j])    # 基于特征值的权重
                
                feature_noise = np.random.normal(0, feature_noise_std, self.n_samples)
                noise += feature_noise * feature_weight / (j + 1)
        
        return y_clean + noise
    
    def generate_dataset(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """
        生成完整的数据集，噪声加到X的不同维度
        Returns:
            X: 带噪声的特征矩阵 (n_samples, n_features)
            y: 目标变量 (n_samples,)
            info: 包含真实参数和其他信息的字典
        """
        X = self._generate_base_features()
        
        # 生成真实系数
        beta = self._generate_true_coefficients()
        
        # 计算无噪声的目标变量
        y_clean = X @ beta
        
        # 添加异方差噪声
        y = self._add_heteroscedastic_noise(y_clean, X)
        
        # 收集信息
        info = {
            'true_beta': self.true_beta,
            'informative_features': self.informative_features,
            'noise_type': self.noise_type,
            'y_clean': y_clean,
            'noise_variance_by_region': self._compute_noise_stats(X, y - y_clean)
        }
        
        return X, y, info
    
    def _compute_noise_stats(self, X: np.ndarray, noise: np.ndarray) -> Dict[str, float]:
        """计算不同区域的噪声统计信息"""
        stats = {}
        
        if self.noise_type == 'heteroscedastic':
            feature_indicator = X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2]
            
            very_low_region = feature_indicator < -1.5
            low_region = (feature_indicator >= -1.5) & (feature_indicator < -0.5)
            mid_region = (feature_indicator >= -0.5) & (feature_indicator < 0.5)
            high_region = (feature_indicator >= 0.5) & (feature_indicator < 1.5)
            very_high_region = feature_indicator >= 1.5
            
            stats['very_low_region_var'] = np.var(noise[very_low_region]) if np.any(very_low_region) else 0
            stats['low_region_var'] = np.var(noise[low_region]) if np.any(low_region) else 0
            stats['mid_region_var'] = np.var(noise[mid_region]) if np.any(mid_region) else 0
            stats['high_region_var'] = np.var(noise[high_region]) if np.any(high_region) else 0
            stats['very_high_region_var'] = np.var(noise[very_high_region]) if np.any(very_high_region) else 0
            
            # 计算噪声方差比值（最大/最小）
            variances = [v for v in [stats['very_low_region_var'], stats['low_region_var'], 
                                   stats['mid_region_var'], stats['high_region_var'], 
                                   stats['very_high_region_var']] if v > 0]
            if len(variances) > 1:
                stats['variance_ratio'] = max(variances) / min(variances)
        
        elif self.noise_type == 'feature_dependent':
            # 计算每个特征相关的噪声方差
            for j in range(min(5, X.shape[1])):
                feature_mask = np.abs(X[:, j]) > np.median(np.abs(X[:, j]))
                stats[f'feature_{j}_high_var'] = np.var(noise[feature_mask]) if np.any(feature_mask) else 0
                stats[f'feature_{j}_low_var'] = np.var(noise[~feature_mask]) if np.any(~feature_mask) else 0
        
        stats['overall_noise_var'] = np.var(noise)
        stats['noise_std'] = np.std(noise)
        stats['noise_range'] = np.max(noise) - np.min(noise)
        
        return stats
    
    def plot_noise_analysis(self, X: np.ndarray, y: np.ndarray, info: Dict[str, Any]):
        """可视化噪声分析"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. 残差 vs 预测值（显示异方差）
        y_pred_clean = X @ info['true_beta']
        residuals = y - y_pred_clean
        
        axes[0, 0].scatter(y_pred_clean, residuals, alpha=0.6)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values (Clean)')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Predicted (Heteroscedasticity)')
        
        # 2. 特征空间中的噪声分布
        if self.noise_type == 'heteroscedastic':
            feature_indicator = X[:, 0] + 0.5 * X[:, 1] - 0.3 * X[:, 2]
            scatter = axes[0, 1].scatter(feature_indicator, residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('Feature Indicator (X0 + 0.5*X1 - 0.3*X2)')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs Feature Indicator')
            plt.colorbar(scatter, ax=axes[0, 1])
        elif self.noise_type == 'feature_dependent':
            scatter = axes[0, 1].scatter(X[:, 0], residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('First Feature')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs First Feature')
            plt.colorbar(scatter, ax=axes[0, 1])
        else:
            feature_sum = np.sum(X[:, :3], axis=1)
            scatter = axes[0, 1].scatter(feature_sum, residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('Sum of First 3 Features')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs Feature Space')
            plt.colorbar(scatter, ax=axes[0, 1])
        
        # 3. 真实系数 vs 索引
        axes[1, 0].bar(range(len(info['true_beta'])), info['true_beta'])
        axes[1, 0].set_xlabel('Feature Index')
        axes[1, 0].set_ylabel('True Coefficient')
        axes[1, 0].set_title('True Coefficients')
        
        # 4. 噪声分布直方图
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, density=True)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Noise Distribution')
        
        plt.tight_layout()
        plt.show()
        
        # 打印噪声统计信息
        print("噪声统计信息:")
        for key, value in info['noise_variance_by_region'].items():
            print(f"{key}: {value:.4f}")
        
        dataset_filename = "heteroscedastic_dataset.png"
        fig_dir = "fig"
        if not os.path.exists(fig_dir):
            os.makedirs(fig_dir)
        plt.savefig(os.path.join(fig_dir, dataset_filename), dpi=300, bbox_inches='tight')


def create_comparison_datasets(n_samples: int = 500, n_features: int = 15) -> Dict[str, Tuple]:
    """
    创建多个不同类型的数据集用于比较研究
    
    Args:
        n_samples: 样本数量
        n_features: 特征维度
        
    Returns:
        包含不同噪声类型数据集的字典
    """
    datasets = {}
    noise_types = ['heteroscedastic', 'mixed_distribution', 'outlier_prone', 'feature_dependent']
    
    for noise_type in noise_types:
        generator = HeteroscedasticDataset(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=6,  # 增加有用特征数量
            noise_type=noise_type,
            random_state=42
        )
        
        X, y, info = generator.generate_dataset()
        datasets[noise_type] = (X, y, info)
    
    return datasets



if __name__ == "__main__":
    # 示例用法
    print("生成异方差数据集示例...")
    # 创建数据集生成器
    dataset_generator = HeteroscedasticDataset(
        n_samples=800,
        n_features=12,
        n_informative=4,
        noise_type='heteroscedastic',
        random_state=42
    )
    
    # 生成数据集
    X, y, info = dataset_generator.generate_dataset()
    
    print(f"数据集形状: X={X.shape}, y={y.shape}")
    print(f"真实有用特征索引: {info['informative_features']}")
    print(f"真实系数: {info['true_beta'][info['informative_features']]}")
    
    # 可视化分析
    dataset_generator.plot_noise_analysis(X, y, info)
    
    # 创建对比数据集
    print("\n创建多种噪声类型的对比数据集...")
    comparison_datasets = create_comparison_datasets()
    
    for noise_type, (X_comp, y_comp, info_comp) in comparison_datasets.items():
        print(f"\n{noise_type} 数据集:")
        print(f"  噪声方差: {info_comp['noise_variance_by_region']['overall_noise_var']:.4f}")


