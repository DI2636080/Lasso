import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import laplace, t, uniform
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional, Dict, Any
import os

class HeteroscedasticDataGenerator:
    """
    Generate datasets with heteroscedastic noise to study limitations of simple L1 regularization.
    """
    
    def __init__(self, 
                 sample_number: int = 1000, 
                 feature_number: int = 20,
                 informative_number: int = 5,
                 noise_pattern: str = 'heteroscedastic',
                 random_seed: Optional[int] = None):
        """
        Initialize the dataset generator.
        Args:
            sample_number: Number of samples
            feature_number: Number of features  
            informative_number: Number of informative features
            noise_pattern: Type of noise ('heteroscedastic', 'mixed_distribution', 'outlier_prone')
            random_seed: Random seed for reproducibility
        """
        self.sample_number = sample_number
        self.feature_number = feature_number
        self.informative_number = informative_number
        self.noise_pattern = noise_pattern
        self.random_seed = random_seed
        
        if random_seed is not None:
            np.random.seed(random_seed)
    
    def _generate_basic_feature_matrix(self) -> np.ndarray:
        """Generate basic feature matrix with some correlations
        Returns:
            feature_matrix_X: feature matrix (sample_number x feature_number)
        """
        # Create random features
        feature_matrix_X = np.random.randn(self.sample_number, self.feature_number)
        
        # Add correlations between features (makes problem more realistic)
        for feature_idx in range(1, min(5, self.feature_number)):
            feature_matrix_X[:, feature_idx] = 0.7 * feature_matrix_X[:, 0] + 0.3 * feature_matrix_X[:, feature_idx]
        
        return feature_matrix_X
    
    def _generate_true_coefficient_vector(self) -> np.ndarray:
        """Generate true coefficients
        Returns:
            beta_vector: true coefficient vector (feature_number x 1)
        """
        beta_vector = np.zeros(self.feature_number)
        
        # Randomly select which features are informative
        informative_feature_indices = np.random.choice(
            self.feature_number, 
            size=self.informative_number, 
            replace=False
        )
        
        # Assign different coefficient values to informative features
        beta_vector[informative_feature_indices] = np.random.uniform(-3, 3, size=self.informative_number)
        
        # Make sure first two coefficients are significant
        beta_vector[informative_feature_indices[:2]] = np.array([2.5, -2.0])
        
        self.true_beta_coeffs = beta_vector
        self.informative_feature_list = informative_feature_indices
        
        return beta_vector
    
    def _add_heteroscedastic_noise_to_target(self, y_clean_target: np.ndarray, feature_matrix_X: np.ndarray) -> np.ndarray:
        """Add different types of noise based on noise_pattern
        Args:
            y_clean_target: clean target variable without noise (sample_number x 1)
            feature_matrix_X: feature matrix (sample_number x feature_number)
        Returns:
            target_y: target variable with added noise (sample_number x 1)
        """
        noise_array = np.zeros(self.sample_number)
        
        if self.noise_pattern == 'heteroscedastic':
            # Noise variance depends on feature values - this is the main challenge
            for sample_idx in range(self.sample_number):
                # Combine multiple features to determine noise level
                feature_indicator_value = feature_matrix_X[sample_idx, 0] + 0.5 * feature_matrix_X[sample_idx, 1] - 0.3 * feature_matrix_X[sample_idx, 2]
                
                # Different noise levels based on feature combination
                if feature_indicator_value < -1.5:
                    noise_std_value = 0.1   # Low noise region
                elif feature_indicator_value < -0.5:
                    noise_std_value = 0.3   # Slightly higher noise
                elif feature_indicator_value < 0.5:
                    noise_std_value = 0.6   # Medium noise
                elif feature_indicator_value < 1.5:
                    noise_std_value = 1.0   # High noise
                else:
                    noise_std_value = 1.5   # Very high noise region
                
                noise_array[sample_idx] = np.random.normal(0, noise_std_value)
        
        elif self.noise_pattern == 'mixed_distribution':
            # Different regions have different noise distributions
            for sample_idx in range(self.sample_number):
                region_type = int((feature_matrix_X[sample_idx, 0] + 2) * self.sample_number / 4) % 3
                
                if region_type == 0:
                    # Region 1: Low noise with normal distribution
                    noise_array[sample_idx] = np.random.normal(0, 0.1)
                elif region_type == 1:
                    # Region 2: Medium noise with Laplace distribution
                    noise_array[sample_idx] = np.random.laplace(-1, 0)
                else:
                    # Region 3: High noise with heavy-tailed distribution
                    noise_array[sample_idx] = np.random.standard_t(2) 
        
        elif self.noise_pattern == 'outlier_prone':
            # Base noise plus systematic outliers
            base_noise_array = np.random.normal(0, 0.15, self.sample_number)
            
            # Probability of outliers depends on features (using sigmoid function)
            outlier_probability = 1 / (1 + np.exp(-2 * (feature_matrix_X[:, 0] + feature_matrix_X[:, 1])))
            outlier_mask_array = np.random.random(self.sample_number) < outlier_probability * 0.3
            
            # Outlier magnitude also depends on features
            outlier_magnitude_values = 3.0 + 2.0 * np.abs(feature_matrix_X[outlier_mask_array, 0])
            base_noise_array[outlier_mask_array] += np.random.normal(0, outlier_magnitude_values)
            
            noise_array = base_noise_array
        
        elif self.noise_pattern == 'feature_dependent':
            # Each feature contributes different noise characteristics
            noise_array = np.zeros(self.sample_number)
            
            for feature_j in range(min(5, self.feature_number)):  # Use first 5 features
                feature_noise_std_val = 0.1 + 0.3 * feature_j  # Increasing noise standard deviation
                feature_weight_val = np.abs(feature_matrix_X[:, feature_j])    # Weight based on feature values
                
                feature_noise_component = np.random.normal(0, feature_noise_std_val, self.sample_number)
                noise_array += feature_noise_component * feature_weight_val / (feature_j + 1)
        
        return y_clean_target + noise_array
    
    def generate_complete_dataset(self) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        """generate complete dataset with heteroscedastic noise
        Returns:
            feature_matrix_X: feature matrix with noise (sample_number x feature_number)
            target_y: target variable (sample_number x 1)
            dataset_info: dictionary containing true parameters and other information
        """
        feature_matrix_X = self._generate_basic_feature_matrix()
        
        # generate true coefficients
        beta_coefficients = self._generate_true_coefficient_vector()
        
        # compute clean target variable without noise
        y_clean_values = feature_matrix_X @ beta_coefficients
        
        # add heteroscedastic noise
        target_y = self._add_heteroscedastic_noise_to_target(y_clean_values, feature_matrix_X)
        
        dataset_info = {
            'true_beta_coeffs': self.true_beta_coeffs,
            'informative_feature_list': self.informative_feature_list,
            'noise_pattern': self.noise_pattern,
            'y_clean_values': y_clean_values,
            'noise_variance_by_regions': self._compute_noise_statistical_info(feature_matrix_X, target_y - y_clean_values)
        }
        
        return feature_matrix_X, target_y, dataset_info
    
    def _compute_noise_statistical_info(self, feature_matrix_X: np.ndarray, noise_array: np.ndarray) -> Dict[str, float]:
        """compute noise statistical information for different regions
        Args:
            feature_matrix_X: feature matrix (sample_number x feature_number)
            noise_array: noise array (sample_number x 1)
        Returns:
            statistical_results: dictionary containing noise statistics
        """
        statistical_results = {}
        
        if self.noise_pattern == 'heteroscedastic':
            feature_indicator_val = feature_matrix_X[:, 0] + 0.5 * feature_matrix_X[:, 1] - 0.3 * feature_matrix_X[:, 2]
            
            very_low_region_mask = feature_indicator_val < -1.5
            low_region_mask = (feature_indicator_val >= -1.5) & (feature_indicator_val < -0.5)
            mid_region_mask = (feature_indicator_val >= -0.5) & (feature_indicator_val < 0.5)
            high_region_mask = (feature_indicator_val >= 0.5) & (feature_indicator_val < 1.5)
            very_high_region_mask = feature_indicator_val >= 1.5
            
            statistical_results['very_low_region_var'] = np.var(noise_array[very_low_region_mask]) if np.any(very_low_region_mask) else 0
            statistical_results['low_region_var'] = np.var(noise_array[low_region_mask]) if np.any(low_region_mask) else 0
            statistical_results['mid_region_var'] = np.var(noise_array[mid_region_mask]) if np.any(mid_region_mask) else 0
            statistical_results['high_region_var'] = np.var(noise_array[high_region_mask]) if np.any(high_region_mask) else 0
            statistical_results['very_high_region_var'] = np.var(noise_array[very_high_region_mask]) if np.any(very_high_region_mask) else 0
            
            # compute noise variance ratio (max/min)
            variance_list = [v for v in [statistical_results['very_low_region_var'], statistical_results['low_region_var'], 
                                   statistical_results['mid_region_var'], statistical_results['high_region_var'], 
                                   statistical_results['very_high_region_var']] if v > 0]
            if len(variance_list) > 1:
                statistical_results['variance_ratio'] = max(variance_list) / min(variance_list)
        
        elif self.noise_pattern == 'feature_dependent':
            # compute each feature related noise variance
            for feature_j in range(min(5, feature_matrix_X.shape[1])):
                feature_mask_array = np.abs(feature_matrix_X[:, feature_j]) > np.median(np.abs(feature_matrix_X[:, feature_j]))
                statistical_results[f'feature_{feature_j}_high_var'] = np.var(noise_array[feature_mask_array]) if np.any(feature_mask_array) else 0
                statistical_results[f'feature_{feature_j}_low_var'] = np.var(noise_array[~feature_mask_array]) if np.any(~feature_mask_array) else 0
        
        statistical_results['overall_noise_var'] = np.var(noise_array)
        statistical_results['noise_std'] = np.std(noise_array)
        statistical_results['noise_range'] = np.max(noise_array) - np.min(noise_array)
        
        return statistical_results
    
    def plot_noise_analysis_chart(self, feature_matrix_X: np.ndarray, target_y: np.ndarray, dataset_info: Dict[str, Any]):
        """visualize noise analysis
        Args:
            feature_matrix_X: feature matrix (sample_number x feature_number)
            target_y: target variable (sample_number x 1)
            dataset_info: dictionary containing dataset information
        """
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 1. residual vs predicted values (show heteroscedasticity)
        y_pred_clean = feature_matrix_X @ dataset_info['true_beta_coeffs']
        residuals = target_y - y_pred_clean
        
        axes[0, 0].scatter(y_pred_clean, residuals, alpha=0.6)
        axes[0, 0].axhline(y=0, color='r', linestyle='--')
        axes[0, 0].set_xlabel('Predicted Values (Clean)')
        axes[0, 0].set_ylabel('Residuals')
        axes[0, 0].set_title('Residuals vs Predicted (Heteroscedasticity)')
        
        # 2. noise distribution in feature space
        if self.noise_pattern == 'heteroscedastic':
            feature_indicator = feature_matrix_X[:, 0] + 0.5 * feature_matrix_X[:, 1] - 0.3 * feature_matrix_X[:, 2]
            scatter = axes[0, 1].scatter(feature_indicator, residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('Feature Indicator (X0 + 0.5*X1 - 0.3*X2)')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs Feature Indicator')
            plt.colorbar(scatter, ax=axes[0, 1])
        elif self.noise_pattern == 'feature_dependent':
            scatter = axes[0, 1].scatter(feature_matrix_X[:, 0], residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('First Feature')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs First Feature')
            plt.colorbar(scatter, ax=axes[0, 1])
        else:
            feature_sum = np.sum(feature_matrix_X[:, :3], axis=1)
            scatter = axes[0, 1].scatter(feature_sum, residuals, 
                                       c=np.abs(residuals), cmap='viridis', alpha=0.6)
            axes[0, 1].set_xlabel('Sum of First 3 Features')
            axes[0, 1].set_ylabel('Residuals')
            axes[0, 1].set_title('Noise vs Feature Space')
            plt.colorbar(scatter, ax=axes[0, 1])
        
        # 3. true coefficients vs index
        axes[1, 0].bar(range(len(dataset_info['true_beta_coeffs'])), dataset_info['true_beta_coeffs'])
        axes[1, 0].set_xlabel('Feature Index')
        axes[1, 0].set_ylabel('True Coefficient')
        axes[1, 0].set_title('True Coefficients')
        
        # 4. noise distribution histogram
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, density=True)
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Density')
        axes[1, 1].set_title('Noise Distribution')
        
        plt.tight_layout()
        plt.show()
        
        # print noise statistical information
        print("noise statistical information:")
        for key, value in dataset_info['noise_variance_by_regions'].items():
            print(f"{key}: {value:.4f}")
        
        dataset_filename = "heteroscedastic_dataset.png"
        fig_dir = "fig"
        if not os.path.exists(fig_dir):
            os.makedirs(fig_dir)
        plt.savefig(os.path.join(fig_dir, dataset_filename), dpi=300, bbox_inches='tight')


def create_comparison_datasets(sample_count: int = 500, feature_count: int = 15) -> Dict[str, Tuple]:
    """create multiple different types of datasets for comparison study
    Args:
        sample_count: number of samples
        feature_count: feature dimension
    Returns:
        dataset_collection: dictionary containing different noise type datasets
    """
    dataset_collection = {}
    noise_pattern_types = ['heteroscedastic', 'mixed_distribution', 'outlier_prone', 'feature_dependent']
    
    for noise_pattern_type in noise_pattern_types:
        data_generator = HeteroscedasticDataGenerator(
            sample_number=sample_count,
            feature_number=feature_count,
            informative_number=6,  # increase useful feature number
            noise_pattern=noise_pattern_type,
            random_seed=42
        )
        
        feature_matrix_X, target_y, dataset_info = data_generator.generate_complete_dataset()
        dataset_collection[noise_pattern_type] = (feature_matrix_X, target_y, dataset_info)
    
    return dataset_collection



if __name__ == "__main__":
    print("generating heteroscedastic dataset example")
    my_dataset_generator = HeteroscedasticDataGenerator(
        sample_number=800,
        feature_number=12,
        informative_number=4,
        noise_pattern='heteroscedastic',
        random_seed=42
    )
    
    # generate dataset
    feature_matrix_X, target_y, dataset_info = my_dataset_generator.generate_complete_dataset()
    
    print(f"dataset shape: X={feature_matrix_X.shape}, y={target_y.shape}")
    print(f"true useful feature indices: {dataset_info['informative_feature_list']}")
    print(f"true coefficients: {dataset_info['true_beta_coeffs'][dataset_info['informative_feature_list']]}")
    
    # visualization analysis
    my_dataset_generator.plot_noise_analysis_chart(feature_matrix_X, target_y, dataset_info)
    
    # create comparison datasets
    print("\ncreate multiple noise type comparison datasets...")
    comparison_dataset_collection = create_comparison_datasets()
    
    for noise_pattern_type, (X_comparison, y_comparison, info_comparison) in comparison_dataset_collection.items():
        print(f"\n{noise_pattern_type} dataset:")
        print(f"  noise variance: {info_comparison['noise_variance_by_regions']['overall_noise_var']:.4f}")


