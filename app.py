import streamlit as st
import pandas as pd
import os

from drift.ks_test import calculate_ks_stat
from drift.chi_square import calculate_chi_square
from drift.psi import calculate_psi
from drift.pca_wasserstein import calculate_pca_wasserstein
from utils import plot_numerical_drift, plot_categorical_drift

st.set_page_config(page_title="Data Drift Monitoring Dashboard", page_icon="🚀", layout="wide")

st.title("🚀 ML Data Drift Detection & Monitoring Dashboard")
st.markdown("""
This dashboard monitors data drift between a **reference dataset** (e.g., training data) 
and a **current dataset** (e.g., incoming/live data).
""")

# Setup Sidebar
st.sidebar.header("Configuration")

ref_data = None
cur_data = None

st.sidebar.subheader("Upload Datasets")
uploaded_ref = st.sidebar.file_uploader("Upload Reference Dataset (CSV)", type="csv")
uploaded_cur = st.sidebar.file_uploader("Upload Current Dataset (CSV)", type="csv")

if uploaded_ref is not None:
    ref_data = pd.read_csv(uploaded_ref)
if uploaded_cur is not None:
    cur_data = pd.read_csv(uploaded_cur)

if ref_data is None or cur_data is None:
    st.warning("Please upload both Reference and Current datasets from the sidebar to begin analysis, or generate the default mock data first.")
    st.stop()
    
# 1. Data Overview
st.header("📊 1. Data Overview")
col1, col2 = st.columns(2)
with col1:
    st.subheader("Reference Data")
    st.write(f"**Shape:** {ref_data.shape[0]} rows, {ref_data.shape[1]} columns")
    st.dataframe(ref_data.head(), use_container_width=True)
with col2:
    st.subheader("Current Data")
    st.write(f"**Shape:** {cur_data.shape[0]} rows, {cur_data.shape[1]} columns")
    st.dataframe(cur_data.head(), use_container_width=True)

st.sidebar.subheader("Select Features for Drift Check")
common_cols = [c for c in ref_data.columns if c in cur_data.columns]
selected_features = st.sidebar.multiselect(
    "Choose main features to check drift (remove 'name' or other non-predictive columns)",
    options=common_cols,
    default=common_cols
)

if not selected_features:
    st.warning("Please select at least one feature to process.")
    st.stop()

# Determine feature types
numeric_features = [f for f in selected_features if pd.api.types.is_numeric_dtype(ref_data[f])]
categorical_features = [f for f in selected_features if f not in numeric_features and not pd.api.types.is_datetime64_any_dtype(ref_data[f])]

# 2. Drift Analysis
st.header("🔍 2. Feature-wise Drift Analysis")

max_psi = 0.0
stats_results = []
drifted_features = []

for feature in selected_features:
    if feature in numeric_features:
        # KS Test
        res_ks = calculate_ks_stat(ref_data[feature], cur_data[feature])
        # PSI
        res_psi = calculate_psi(ref_data[feature], cur_data[feature])
        
        max_psi = max(max_psi, res_psi['stat'])
        is_drifted = res_ks['drift_detected'] or res_psi['drift_detected']
        if is_drifted: drifted_features.append(feature)
        
        stats_results.append({
            'Feature': feature,
            'Type': 'Numerical',
            'KS p-value': round(res_ks['p_value'], 4),
            'PSI': round(res_psi['stat'], 4),
            'Status': '🔴 Drift' if is_drifted else '🟢 No Drift'
        })
        
    elif feature in categorical_features:
        # Chi-Square
        res_chi = calculate_chi_square(ref_data[feature], cur_data[feature])
        # PSI
        res_psi = calculate_psi(ref_data[feature], cur_data[feature])
        
        max_psi = max(max_psi, res_psi['stat'])
        is_drifted = res_chi['drift_detected'] or res_psi['drift_detected']
        if is_drifted: drifted_features.append(feature)
        
        stats_results.append({
            'Feature': feature,
            'Type': 'Categorical',
            'Chi2 p-value': round(res_chi['p_value'], 4),
            'PSI': round(res_psi['stat'], 4),
            'Status': '🔴 Drift' if is_drifted else '🟢 No Drift'
        })

# Compute PCA + Wasserstein for numerical features
if len(numeric_features) > 0:
    st.subheader("Covariate Drift Detection (PCA + Wasserstein)")
    pca_wass_res = calculate_pca_wasserstein(ref_data, cur_data, numeric_features)
    st.write(f"**Average Wasserstein Distance across Principal Components:** {pca_wass_res['distance']:.4f}")
    if pca_wass_res['drift_detected']:
        st.error("🔴 **Covariate drift detected between datasets!**")
    else:
        st.success("🟢 **No significant covariate drift detected.**")

stats_df = pd.DataFrame(stats_results)

# Drift Summary
st.subheader("Drift Summary")
col_s1, col_s2, col_s3 = st.columns(3)
col_s1.metric("Total Features Analyzed", len(stats_results))
col_s2.metric("Features with Drift", len(drifted_features))
status_color = "🟢 Stable" if len(drifted_features) == 0 else "🔴 Action Required" if len(drifted_features) > len(stats_results)/2 else "🟡 Moderate Shift"
col_s3.metric("System Status", status_color)

st.dataframe(stats_df, use_container_width=True)

# 3. Visualizations
st.header("📈 3. Visualizations for Selected Features")

if not selected_features:
    st.error("No features available for visualization.")
else:
    for feature in selected_features:
        if feature in numeric_features:
            fig = plot_numerical_drift(ref_data, cur_data, feature)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)
        elif feature in categorical_features:
            fig = plot_categorical_drift(ref_data, cur_data, feature)
            if fig is not None:
                st.plotly_chart(fig, use_container_width=True)

# 4. Final Verdict Engine
st.header("🎯 Final Verdict Engine")
verdict_message = ""
verdict_title = ""

if max_psi < 0.1:
    verdict_title = "🟢 No Drift"
    verdict_message = "No significant drift detected. Model can continue to be used safely."
elif max_psi < 0.2:
    verdict_title = "🟡 Slight Drift"
    verdict_message = "Very slight drift detected. Model can still be used, but retraining may improve performance."
elif max_psi < 0.25:
    verdict_title = "🟠 Moderate Drift"
    verdict_message = "Moderate drift detected. Model can still be used if prediction importance is low, but retraining is recommended."
else:
    verdict_title = "🔴 Significant Drift"
    verdict_message = "Significant drift detected. Current model should not be trusted. Retraining on recent data is strongly recommended."

st.markdown(f"### {verdict_title}")
st.info(verdict_message)

# 5. Detailed Test Explanations
with st.expander("ℹ️ How are these tests calculated?"):
    st.markdown("""
    ### 1. Kolmogorov-Smirnov (KS) Test (Numerical)
    Measures the maximum distance between the empirical CDFs of the reference and current distributions.
    If the distance is large (p-value < 0.05), we reject the null hypothesis that they come from the same distribution.
    
    ### 2. Chi-Square Test (Categorical)
    Checks if the frequency distribution of categorical variables in the current data significantly differs from the expected frequencies derived from the reference data.
    
    ### 3. Population Stability Index (PSI)
    A metric commonly used in industry to quantify the shift in population distribution.
    * `PSI < 0.1`: No significant drift
    * `0.1 <= PSI < 0.2`: Slight drift
    * `0.2 <= PSI < 0.25`: Moderate drift
    * `PSI >= 0.25`: Significant drift
    
    ### 4. PCA + Wasserstein Distance (Covariates)
    Computes Principal Components of numerical inputs, tracking geometric displacement by computing 
    Wasserstein distance recursively on the component axes. Captures structural distribution shifts.
    """)
