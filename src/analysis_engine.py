import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans

def enrich_and_model(filepath: str = "data/rural_household_survey.csv"):
    df = pd.read_csv(filepath)

    # 1. Economic Welfare Ratios
    df["Per_Capita_Income_INR"] = (df["Monthly_Income_INR"] / df["Household_Size"]).round(0)
    df["Engel_Food_Share_Pct"] = ((df["Monthly_Food_Exp_INR"] / df["Monthly_Income_INR"]) * 100).round(1)
    df["Debt_to_Annual_Income_Ratio"] = (df["Total_Debt_INR"] / (df["Monthly_Income_INR"] * 12)).round(2)
    df["Savings_Rate_Pct"] = ((df["Monthly_Savings_INR"] / df["Monthly_Income_INR"]) * 100).round(1)

    # 2. PCA Multidimensional Asset & Welfare Index (0-100 scale)
    asset_cols = ["Pucca_House", "Clean_Cooking_LPG", "Sanitation_Access", "Digital_Banking", "Female_Edu_Years"]
    scaler = StandardScaler()
    scaled_assets = scaler.fit_transform(df[asset_cols])
    pca = PCA(n_components=1)
    pc1 = pca.fit_transform(scaled_assets).flatten()
    # Ensure positive orientation with Female_Edu_Years
    if np.corrcoef(pc1, df["Female_Edu_Years"])[0, 1] < 0:
        pc1 = -pc1
    df["PCA_Welfare_Index"] = (((pc1 - pc1.min()) / (pc1.max() - pc1.min())) * 100).round(1)

    # 3. K-Means Socioeconomic Segmentation (4 Household Personas)
    cluster_features = ["Per_Capita_Income_INR", "Engel_Food_Share_Pct", "Debt_to_Annual_Income_Ratio", "PCA_Welfare_Index"]
    X_clust = scaler.fit_transform(df[cluster_features])
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    raw_clusters = kmeans.fit_predict(X_clust)

    # Order clusters from lowest to highest mean Per_Capita_Income for consistent naming
    df["_raw_c"] = raw_clusters
    order = df.groupby("_raw_c")["Per_Capita_Income_INR"].mean().sort_values().index.tolist()
    persona_labels = {
        order[0]: "1. Acute Vulnerable (High Food Share)",
        order[1]: "2. Credit-Stressed Marginal",
        order[2]: "3. Transitioning Diversified",
        order[3]: "4. Asset-Secure Resilient"
    }
    df["Socioeconomic_Segment"] = df["_raw_c"].map(persona_labels)
    df.drop(columns=["_raw_c"], inplace=True)

    # 4. Statistical Hypothesis Tests
    groups = [g["Per_Capita_Income_INR"].values for _, g in df.groupby("Landholding_Tier")]
    kw_stat, kw_pval = stats.kruskal(*groups)

    shg_inf = df[df["SHG_Member"] == 1]["Interest_Rate_APR"]
    non_shg_inf = df[df["SHG_Member"] == 0]["Interest_Rate_APR"]
    mw_stat, mw_pval = stats.mannwhitneyu(shg_inf, non_shg_inf, alternative="less")

    # 5. OLS Econometric Regression on Monthly Savings
    ols_model = smf.ols(
        "Monthly_Savings_INR ~ Non_Farm_Diversified + SHG_Member + Female_Edu_Years + Total_Debt_INR + C(Landholding_Tier)",
        data=df
    ).fit()

    stats_summary = {
        "kruskal_stat": round(kw_stat, 2),
        "kruskal_pval": kw_pval,
        "mannwhitney_pval": mw_pval,
        "shg_mean_apr": round(shg_inf[shg_inf > 0].mean(), 1),
        "non_shg_mean_apr": round(non_shg_inf[non_shg_inf > 0].mean(), 1),
        "ols_r2": round(ols_model.rsquared, 3),
        "ols_params": ols_model.params.round(2).to_dict(),
        "ols_pvalues": ols_model.pvalues.round(4).to_dict()
    }

    return df, stats_summary

if __name__ == "__main__":
    enriched_df, summary = enrich_and_model()
    enriched_df.to_csv("data/rural_household_enriched.csv", index=False)
    print("Model pipeline complete. OLS R-squared:", summary["ols_r2"])
    print(enriched_df["Socioeconomic_Segment"].value_counts())
