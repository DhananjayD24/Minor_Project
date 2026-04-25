import pandas as pd
from scipy.stats import chisquare

def calculate_chi_square(reference_data, current_data):
    """
    Calculates the Chi-Square statistic and p-value.
    Used for categorical features.
    
    Returns:
        dict: Chi-Square statistic, p-value, and whether drift is detected (p < 0.05).
    """
    # Drop NaNs
    ref_col = reference_data.dropna().astype(str)
    cur_col = current_data.dropna().astype(str)
    
    if ref_col.empty or cur_col.empty:
        return {'stat': 0.0, 'p_value': 1.0, 'drift_detected': False}

    ref_counts = ref_col.value_counts().sort_index()
    cur_counts = cur_col.value_counts().sort_index()
    
    # Align categories
    all_cats = set(ref_counts.index).union(set(cur_counts.index))
    
    ref_freq = []
    cur_freq = []
    
    for cat in all_cats:
        r = ref_counts.get(cat, 0)
        c = cur_counts.get(cat, 0)
        ref_freq.append(r)
        cur_freq.append(c)
        
    # To avoid dividing by zero or issues with zero expected frequencies in scipy:
    # Add a small smoothing constant, or just adjust proportions
    ref_total = sum(ref_freq)
    cur_total = sum(cur_freq)
    
    if ref_total == 0 or cur_total == 0:
        return {'stat': 0, 'p_value': 1.0, 'drift_detected': False}
        
    ref_prop = [r / ref_total for r in ref_freq]
    
    # Expected frequencies in current data size based on reference proportions
    expected_freq = [p * cur_total for p in ref_prop]
    
    # Add a tiny value to expected_freq to avoid division by zero
    expected_freq = [max(e, 1e-5) for e in expected_freq]
    
    # Re-normalize expected_freq to ensure the sum exactly matches cur_total
    # This prevents the ValueError: "sum of observed frequencies must agree with the sum of expected frequencies"
    expected_sum = sum(expected_freq)
    expected_freq = [e * (cur_total / expected_sum) for e in expected_freq]
    
    stat, p_value = chisquare(f_obs=cur_freq, f_exp=expected_freq)
    
    return {
        'stat': stat,
        'p_value': p_value,
        'drift_detected': p_value < 0.05
    }
