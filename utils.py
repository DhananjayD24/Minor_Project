import pandas as pd
import plotly.figure_factory as ff
import plotly.graph_objects as go
import plotly.express as px

def plot_numerical_drift(ref_data, cur_data, feature_name):
    """
    Plots the distribution of a numerical feature for both reference and current datasets.
    """
    ref = pd.to_numeric(ref_data[feature_name], errors='coerce').dropna()
    cur = pd.to_numeric(cur_data[feature_name], errors='coerce').dropna()
    
    if ref.empty or cur.empty:
        fig = go.Figure()
        fig.update_layout(
            title=f"Cannot plot Distribution Shift: {feature_name} (Not enough valid numeric data)",
            template='plotly_white'
        )
        return fig
        
    hist_data = [ref, cur]
    group_labels = ['Reference', 'Current']
    
    # Create distplot with slightly less opacity
    try:
        fig = ff.create_distplot(hist_data, group_labels, show_hist=False, show_rug=False)
        fig.update_layout(
            title=f"Distribution Shift: {feature_name}",
            xaxis_title=feature_name,
            yaxis_title="Density",
            legend=dict(x=0.7, y=0.9),
            template='plotly_white'
        )
        return fig
    except Exception as e:
        fig = go.Figure()
        fig.update_layout(title=f"Error plotting {feature_name}: {e}")
        return fig

def plot_categorical_drift(ref_data, cur_data, feature_name):
    """
    Plots the distribution of a categorical feature for both reference and current datasets.
    """
    ref_col = ref_data[feature_name].dropna().astype(str)
    cur_col = cur_data[feature_name].dropna().astype(str)
    
    if ref_col.empty or cur_col.empty:
        fig = go.Figure()
        fig.update_layout(
            title=f"Cannot plot Distribution Shift: {feature_name} (Not enough categorical data)",
            template='plotly_white'
        )
        return fig
        
    ref_counts = ref_col.value_counts(normalize=True).reset_index()
    ref_counts.columns = [feature_name, 'Proportion']
    ref_counts['Dataset'] = 'Reference'
    
    cur_counts = cur_col.value_counts(normalize=True).reset_index()
    cur_counts.columns = [feature_name, 'Proportion']
    cur_counts['Dataset'] = 'Current'
    
    combined = pd.concat([ref_counts, cur_counts])
    
    fig = px.bar(
        combined, x=feature_name, y='Proportion', color='Dataset', 
        barmode='group', title=f"Distribution Shift: {feature_name}",
        template='plotly_white'
    )
    return fig
