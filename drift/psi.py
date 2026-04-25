import numpy as np
import pandas as pd

def calculate_psi(reference_data, current_data, num_bins=10):
    """
    Calculates the Population Stability Index (PSI).
    Works for both numerical and categorical data.
    
    Returns:
        dict: PSI value and drift level.
    """
    ref = pd.Series(reference_data).dropna()
    cur = pd.Series(current_data).dropna()
    
    if len(ref) == 0 or len(cur) == 0:
        return {'stat': 0.0, 'level': 'No Drift', 'drift_detected': False}

    if pd.api.types.is_numeric_dtype(ref) and pd.api.types.is_numeric_dtype(cur):
        # Numerical data: binning
        bins = pd.qcut(ref, q=num_bins, retbins=True, duplicates='drop')[1]
        
        # Expand limits to include min and max of current
        bins[0] = -np.inf
        bins[-1] = np.inf
        
        ref_percents = pd.cut(ref, bins=bins).value_counts(normalize=True).sort_index()
        cur_percents = pd.cut(cur, bins=bins).value_counts(normalize=True).sort_index()
    else:
        # Categorical data
        all_cats = set(ref.unique()).union(set(cur.unique()))
        ref_percents = ref.value_counts(normalize=True).reindex(list(all_cats), fill_value=0)
        cur_percents = cur.value_counts(normalize=True).reindex(list(all_cats), fill_value=0)
        
    # Replace 0s with a small value to avoid division by zero or log(0)
    ref_percents = ref_percents.replace(0, 0.0001)
    cur_percents = cur_percents.replace(0, 0.0001)
    
    psi_values = (cur_percents - ref_percents) * np.log(cur_percents / ref_percents)
    psi = np.sum(psi_values)
    
    if psi < 0.1:
        level = 'No Drift'
        drift_detected = False
    elif psi < 0.2:
        level = 'Slight Drift'
        drift_detected = True
    elif psi < 0.25:
        level = 'Moderate Drift'
        drift_detected = True
    else:
        level = 'Significant Drift'
        drift_detected = True
        
    return {
        'stat': psi,
        'level': level,
        'drift_detected': drift_detected
    }
