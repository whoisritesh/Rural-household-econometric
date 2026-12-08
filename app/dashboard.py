import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import pandas as pd
import plotly.express as px
from src.analysis_engine import enrich_and_model

st.set_page_config(
    page_title="Rural Household Socioeconomic Analytics",
    page_icon="🏡",
    layout="wide"
)

st.markdown("<style>[data-testid='stMetricValue'] { font-size: 1.6rem; }</style>", unsafe_allow_html=True)

@st.cache_data
def load_pipeline():
    return enrich_and_model()

df, stats_summary = load_pipeline()

# Sidebar Filters
st.sidebar.header("Survey Cohort Filters")
regions = ["All Regions"] + sorted(df["Region"].unique().tolist())
sel_region = st.sidebar.selectbox("Agro-Climatic Region", regions)

lands = ["All Landholding Tiers"] + ["Landless", "Marginal (<1 ha)", "Small (1-2 ha)", "Medium/Large (>2 ha)"]
sel_land = st.sidebar.selectbox("Landholding Category", lands)

filtered = df.copy()
if sel_region != "All Regions":
    filtered = filtered[filtered["Region"] == sel_region]
if sel_land != "All Landholding Tiers":
    filtered = filtered[filtered["Landholding_Tier"] == sel_land]

st.title("Rural Household Socioeconomic & Resilience Analysis")
st.caption(f"Micro-Survey Analytics (n = {len(filtered):,} households) • Region: {sel_region} • Tier: {sel_land}")

# Top KPI Row
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Median Monthly Income", f"₹ {filtered['Monthly_Income_INR'].median():,.0f}")
k2.metric("Avg Engel's Food Share", f"{filtered['Engel_Food_Share_Pct'].mean():.1f}%")
k3.metric("PCA Welfare Index", f"{filtered['PCA_Welfare_Index'].mean():.1f} / 100")
k4.metric("Informal Debt Reliance", f"{(filtered['Credit_Source'] == 'Informal Moneylender').mean()*100:.1f}%")
k5.metric("Net Deficit Households", f"{(filtered['Monthly_Savings_INR'] < 0).mean()*100:.1f}%")

st.divider()

t1, t2, t3, t4 = st.tabs([
    "Engel's Curve & Livelihoods",
    "Credit & Econometric Drivers",
    "ML Household Segmentation",
    "Shock Resilience Simulator"
])

with t1:
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.subheader("Engel's Law: Income vs. Food Expenditure Share")
        fig_engel = px.scatter(
            filtered.sample(min(800, len(filtered)), random_state=42),
            x="Monthly_Income_INR",
            y="Engel_Food_Share_Pct",
            color="Landholding_Tier",
            opacity=0.65,
            labels={
                "Monthly_Income_INR": "Monthly Household Income (₹)",
                "Engel_Food_Share_Pct": "Food Share of Income (%)"
            },
            height=450
        )
        st.plotly_chart(fig_engel, use_container_width=True)

    with c2:
        st.subheader("Income Diversification Effect by Occupation")
        occ_summary = (
            filtered.groupby(["Primary_Occupation", "Non_Farm_Diversified"], as_index=False)["Monthly_Income_INR"]
            .median()
        )
        occ_summary["Income_Streams"] = occ_summary["Non_Farm_Diversified"].map({0: "Single Stream", 1: "Non-Farm Diversified"})
        fig_occ = px.bar(
            occ_summary,
            x="Primary_Occupation",
            y="Monthly_Income_INR",
            color="Income_Streams",
            barmode="group",
            text_auto=".0f",
            labels={"Monthly_Income_INR": "Median Monthly Income (₹)", "Primary_Occupation": "Primary Occupation"},
            height=450
        )
        st.plotly_chart(fig_occ, use_container_width=True)

with t2:
    c1, c2 = st.columns([1, 1])
    with c1:
        st.subheader("Interest Rate (APR) by Credit Source & SHG Status")
        debt_df = filtered[filtered["Credit_Source"] != "No Debt"].copy()
        debt_df["SHG_Status"] = debt_df["SHG_Member"].map({1: "SHG Member", 0: "Non-SHG"})
        fig_box = px.box(
            debt_df,
            x="Credit_Source",
            y="Interest_Rate_APR",
            color="SHG_Status",
            labels={"Interest_Rate_APR": "Annual Interest Rate (%)", "Credit_Source": "Borrowing Channel"},
            height=430
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with c2:
        st.subheader("Econometric OLS Regression: Monthly Savings Drivers")
        st.markdown(f"""
        * **Landholding Income Variance (Kruskal-Wallis H):** `{stats_summary['kruskal_stat']}` (*p* < 0.0001)
        * **SHG vs. Non-SHG Borrowing APR:** `{stats_summary['shg_mean_apr']}%` vs. `{stats_summary['non_shg_mean_apr']}%` (*Mann-Whitney p* < 0.0001)
        * **OLS Model Fit ($R^2$):** `{stats_summary['ols_r2']}`
        """)
        coef_df = pd.DataFrame({
            "Feature": list(stats_summary["ols_params"].keys()),
            "Marginal_Effect_INR": list(stats_summary["ols_params"].values()),
            "P_Value": list(stats_summary["ols_pvalues"].values())
        }).query("Feature != 'Intercept'")
        st.dataframe(coef_df, use_container_width=True, hide_index=True)

with t3:
    st.subheader("K-Means Socioeconomic Personas (PCA Welfare vs. Per-Capita Income)")
    c1, c2 = st.columns([1.3, 1])
    with c1:
        fig_clust = px.scatter(
            filtered.sample(min(1000, len(filtered)), random_state=42),
            x="Per_Capita_Income_INR",
            y="PCA_Welfare_Index",
            color="Socioeconomic_Segment",
            opacity=0.72,
            labels={
                "Per_Capita_Income_INR": "Monthly Per-Capita Income (₹)",
                "PCA_Welfare_Index": "PCA Multidimensional Welfare Score (0-100)"
            },
            height=460
        )
        st.plotly_chart(fig_clust, use_container_width=True)

    with c2:
        seg_table = (
            filtered.groupby("Socioeconomic_Segment", as_index=False)
            .agg(
                Households=("Household_ID", "count"),
                Median_Income=("Monthly_Income_INR", "median"),
                Avg_Food_Share=("Engel_Food_Share_Pct", "mean"),
                Avg_DTI=("Debt_to_Annual_Income_Ratio", "mean")
            )
            .round(1)
        )
        st.dataframe(seg_table, use_container_width=True, hide_index=True)

with t4:
    st.subheader("Interactive Climate & Health Shock Stress-Test Simulator")
    s1, s2 = st.columns(2)
    crop_shock_pct = s1.slider("Agricultural / Income Shock Drop (%)", 0, 50, 20, step=5)
    health_shock_inr = s2.slider("Unexpected Annual Medical Out-of-Pocket Expense (₹)", 0, 40000, 15000, step=2500)

    sim_df = filtered.copy()
    # Apply income drop primarily to cultivation & agri labor households
    agri_mask = sim_df["Primary_Occupation"].isin(["Cultivation", "Agri Wage Labor"])
    sim_df["Stressed_Monthly_Income"] = sim_df["Monthly_Income_INR"]
    sim_df.loc[agri_mask, "Stressed_Monthly_Income"] *= (1 - crop_shock_pct / 100)
    sim_df["Stressed_Monthly_Savings"] = (
        sim_df["Stressed_Monthly_Income"] - sim_df["Monthly_Total_Exp_INR"] - (health_shock_inr / 12)
    )

    baseline_deficit = (filtered["Monthly_Savings_INR"] < 0).mean() * 100
    stressed_deficit = (sim_df["Stressed_Monthly_Savings"] < 0).mean() * 100
    newly_vulnerable = int(((filtered["Monthly_Savings_INR"] >= 0) & (sim_df["Stressed_Monthly_Savings"] < 0)).sum())

    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline Deficit Households", f"{baseline_deficit:.1f}%")
    m2.metric("Post-Shock Deficit Households", f"{stressed_deficit:.1f}%", delta=f"+{stressed_deficit - baseline_deficit:.1f}%", delta_color="inverse")
    m3.metric("Households Pushed into Debt Spiral", f"{newly_vulnerable:,} HHs")

    impact_by_seg = (
        sim_df.assign(In_Deficit=sim_df["Stressed_Monthly_Savings"] < 0)
        .groupby("Socioeconomic_Segment", as_index=False)["In_Deficit"]
        .mean()
    )
    impact_by_seg["Deficit_Pct"] = (impact_by_seg["In_Deficit"] * 100).round(1)
    fig_sim = px.bar(
        impact_by_seg,
        x="Socioeconomic_Segment",
        y="Deficit_Pct",
        color="Socioeconomic_Segment",
        text="Deficit_Pct",
        range_y=[0, 105],
        labels={"Deficit_Pct": "Post-Shock Deficit Share (%)"},
        height=380
    )
    fig_sim.update_traces(textposition="outside")
    st.plotly_chart(fig_sim, use_container_width=True)
