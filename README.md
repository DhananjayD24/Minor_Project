# 🚀 ML Data Drift Detection & Monitoring Dashboard

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.42.0-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Pandas](https://img.shields.io/badge/Pandas-2.2.3-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A premium, state-of-the-art dashboard designed to monitor and detect **Data Drift** in Machine Learning pipelines. This tool ensures your models remain reliable and accurate by identifying shifts in data distributions between training (Reference) and production (Current) environments.

![Dashboard Preview](file:///C:/Users/dhana/.gemini/antigravity/brain/2624f430-a1ea-4022-b6cd-42c213fb0dfb/dashboard_preview_1777110085475.png)

## ✨ Key Features

-   **📊 Automated Feature Analysis**: Intelligent detection of Numerical and Categorical features.
-   **🔍 Multi-Dimensional Drift Detection**:
    -   **Kolmogorov-Smirnov (KS) Test**: High-precision statistical testing for numerical distribution shifts.
    -   **Chi-Square Test**: Robust analysis for categorical frequency variations.
    -   **Population Stability Index (PSI)**: Industry-standard metric for quantifying population shifts.
    -   **Covariate Drift (PCA + Wasserstein)**: Advanced geometric detection using Principal Component Analysis and Wasserstein distance to capture structural shifts.
-   **📈 Interactive Visualizations**: Real-time Plotly charts visualizing distribution overlaps and density shifts.
-   **🎯 Final Verdict Engine**: Automated decision-making system that categorizes drift severity and provides actionable recommendations.
-   **💎 Premium UI**: Modern dashboard with a focus on UX, featuring clear status indicators and glassmorphism-inspired design.

## 🛠️ Tech Stack

-   **Frontend & Dashboard**: [Streamlit](https://streamlit.io/)
-   **Data Processing**: [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/)
-   **Statistical Analysis**: [SciPy](https://scipy.org/), [Evidently AI](https://www.evidentlyai.com/)
-   **Visualizations**: [Plotly](https://plotly.com/), [Matplotlib](https://matplotlib.org/)
-   **Dimensionality Reduction**: [Scikit-Learn](https://scikit-learn.org/)

## 🚀 Getting Started

### 1. Installation

Clone the repository and install dependencies:

```bash
# Clone the repository
git clone https://github.com/your-repo/drift-detection-dashboard.git
cd drift-detection-dashboard

# Create a virtual environment
python -m venv venv
source venv/bin/activate  # On Windows use `venv\Scripts\activate`

# Install requirements
pip install -r requirements.txt
```

### 2. Generate Sample Data

To test the dashboard immediately, generate mock reference and current datasets:

```bash
python generate_mock_data.py
```
This will create `data/reference.csv` and `data/current.csv`.

### 3. Launch the Dashboard

```bash
streamlit run app.py
```

## 📖 How It Works

1.  **Upload**: Provide your **Reference Dataset** (Training Data) and **Current Dataset** (Live Data).
2.  **Configure**: Select specific features to monitor, excluding irrelevant columns (e.g., IDs, Names).
3.  **Analyze**: The dashboard automatically runs the suite of statistical tests.
4.  **Visualize**: Explore the distribution charts to understand *where* and *how* the data has shifted.
5.  **Act**: Follow the **Final Verdict Engine's** advice (e.g., "Retraining Recommended").

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---
*Built with ❤️ for reliable Machine Learning.*
