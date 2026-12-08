# Rural Household Econometric & Socioeconomic Analysis

Micro-level econometric and machine learning analytics modeling income diversification, informal debt vulnerability, multidimensional welfare, and climate/health shock resilience across **2,500 rural households**.

## Analytical Highlights
- **Engel's Law & Livelihood Diversification:** Evaluates food expenditure shares across landholding tiers and quantifies the median income lift from non-farm income diversification.
- **Econometric & Hypothesis Testing:** Kruskal-Wallis variance testing across landholdings, Mann-Whitney U comparison of SHG vs. non-SHG borrowing APRs (17.3% vs. 30.3%), and OLS regression on monthly household savings (R² = 0.433).
- **Unsupervised ML Segmentation:** Combines Principal Component Analysis (PCA) Multidimensional Welfare Indexing with K-Means clustering to segment households into 4 actionable resilience personas.
- **Interactive Shock Stress-Test Simulator:** Simulates agricultural income drops and medical out-of-pocket shocks to measure solvency thresholds across socioeconomic tiers.

## Run Locally
    python3 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    python3 src/generate_survey.py
    python3 src/analysis_engine.py
    streamlit run app/dashboard.py
