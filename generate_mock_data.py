import pandas as pd
import numpy as np
import os

np.random.seed(42)

# Reference data
n_ref = 1000
ref_data = pd.DataFrame({
    'age': np.random.normal(35, 10, n_ref),
    'income': np.random.lognormal(10, 1, n_ref),
    'credit_score': np.random.normal(650, 50, n_ref),
    'category': np.random.choice(['A', 'B', 'C'], p=[0.5, 0.3, 0.2], size=n_ref)
})

# Current data (with some drift)
n_cur = 800
cur_data = pd.DataFrame({
    'age': np.random.normal(40, 12, n_cur), # Drifted (mean & std increased)
    'income': np.random.lognormal(10, 1, n_cur), # No drift
    'credit_score': np.random.normal(620, 60, n_cur), # Drifted (mean decreased, std increased)
    'category': np.random.choice(['A', 'B', 'C'], p=[0.2, 0.5, 0.3], size=n_cur) # Drifted (probs changed)
})

os.makedirs('data', exist_ok=True)
ref_data.to_csv('data/reference.csv', index=False)
cur_data.to_csv('data/current.csv', index=False)

print("Mock datasets created successfully.")
