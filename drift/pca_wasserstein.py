import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from scipy.stats import wasserstein_distance

def calculate_pca_wasserstein(ref_data, cur_data, numerical_features):
    """
    Calculates Covariate drift using PCA + Wasserstein distance on numerical features.
    """
    if not numerical_features:
        return {'distance': 0.0, 'drift_detected': False, 'message': 'No numerical features for covariate drift.'}
        
    ref_num = ref_data[numerical_features].dropna()
    cur_num = cur_data[numerical_features].dropna()
    
    if len(ref_num) < 2 or len(cur_num) < 2:
        return {'distance': 0.0, 'drift_detected': False, 'message': 'Not enough data samples.'}
        
    scaler = StandardScaler()
    ref_scaled = scaler.fit_transform(ref_num)
    cur_scaled = scaler.transform(cur_num)
    
    n_components = min(2, len(numerical_features))
    pca = PCA(n_components=n_components)
    
    ref_pca = pca.fit_transform(ref_scaled)
    cur_pca = pca.transform(cur_scaled)
    
    # Calculate wasserstein distance for each principal component and average them
    distances = []
    for i in range(ref_pca.shape[1]):
        dist = wasserstein_distance(ref_pca[:, i], cur_pca[:, i])
        distances.append(dist)
        
    avg_distance = np.mean(distances)
    
    # Threshold for Wasserstein distance could be set to 0.1 or 0.2 (Heuristic)
    drift_detected = avg_distance > 0.1
    
    return {
        'distance': avg_distance,
        'drift_detected': drift_detected,
        'message': 'Drift Details computed across principal components.'
    }
