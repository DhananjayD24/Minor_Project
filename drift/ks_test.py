from scipy.stats import ks_2samp

def calculate_ks_stat(reference_data, current_data):
    """
    Calculates the Kolmogorov-Smirnov (KS) statistic and p-value.
    Used for numerical features.
    
    Returns:
        dict: KS statistic, p-value, and whether drift is detected (p < 0.05).
    """
    # Drop NaNs and coerce to numeric just in case
    import pandas as pd
    ref = pd.to_numeric(reference_data, errors='coerce').dropna()
    cur = pd.to_numeric(current_data, errors='coerce').dropna()
    
    if len(ref) == 0 or len(cur) == 0:
        return {
            'stat': 0.0,
            'p_value': 1.0,
            'drift_detected': False
        }
        
    stat, p_value = ks_2samp(ref, cur)
    
    return {
        'stat': stat,
        'p_value': p_value,
        'drift_detected': p_value < 0.05
    }
