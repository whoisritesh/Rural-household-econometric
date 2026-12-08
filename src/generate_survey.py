import os
import numpy as np
import pandas as pd

np.random.seed(108)
N = 2500

regions = ["Coastal Belt", "Western Plateau", "Southern Tribal", "Northern Industrial"]
region_probs = [0.32, 0.25, 0.23, 0.20]

land_tiers = ["Landless", "Marginal (<1 ha)", "Small (1-2 ha)", "Medium/Large (>2 ha)"]
land_probs = [0.28, 0.42, 0.20, 0.10]

occupations = ["Cultivation", "Agri Wage Labor", "Non-Farm Enterprise", "Salaried / Remittance"]

rows = []
for i in range(1, N + 1):
    region = np.random.choice(regions, p=region_probs)
    land = np.random.choice(land_tiers, p=land_probs)
    hh_size = int(np.clip(np.random.normal(4.6, 1.4), 2, 10))
    female_edu_yrs = int(np.clip(np.random.normal(6.2 if region == "Coastal Belt" else 4.1, 3.5), 0, 15))
    shg_member = np.random.choice([1, 0], p=[0.58, 0.42])

    # Primary occupation conditioned on landholding
    if land == "Landless":
        occ = np.random.choice(occupations, p=[0.05, 0.55, 0.22, 0.18])
    elif land == "Marginal (<1 ha)":
        occ = np.random.choice(occupations, p=[0.48, 0.24, 0.16, 0.12])
    elif land == "Small (1-2 ha)":
        occ = np.random.choice(occupations, p=[0.68, 0.08, 0.14, 0.10])
    else:
        occ = np.random.choice(occupations, p=[0.75, 0.02, 0.13, 0.10])

    non_farm_secondary = 1 if (occ in ["Non-Farm Enterprise", "Salaried / Remittance"] or np.random.rand() < 0.36) else 0

    # Monthly Household Income (INR)
    base_inc = {
        "Landless": 8200,
        "Marginal (<1 ha)": 10800,
        "Small (1-2 ha)": 15400,
        "Medium/Large (>2 ha)": 24500
    }[land]
    div_bonus = 3200 if non_farm_secondary else 0
    edu_bonus = female_edu_yrs * 280
    reg_mult = 1.15 if region == "Coastal Belt" else (0.86 if region == "Southern Tribal" else 1.0)

    monthly_income = round(max(4200, np.random.lognormal(np.log((base_inc + div_bonus + edu_bonus) * reg_mult), 0.34)), 0)

    # Consumption & Engel's Food Share (poorer households spend higher % on food)
    food_share = np.clip(0.68 - (monthly_income / 95000) + np.random.normal(0, 0.05), 0.28, 0.78)
    monthly_food_exp = round(monthly_income * food_share, 0)
    monthly_nonfood_exp = round(monthly_income * np.clip(np.random.uniform(0.22, 0.38), 0.18, 0.45), 0)
    monthly_total_exp = min(monthly_income * 1.18, monthly_food_exp + monthly_nonfood_exp)
    monthly_savings = round(monthly_income - monthly_total_exp, 0)

    # Credit Source & Debt Burden
    has_debt = np.random.rand() < 0.64
    if not has_debt:
        credit_source = "No Debt"
        total_debt = 0
        interest_apr = 0.0
    else:
        if shg_member and np.random.rand() < 0.62:
            credit_source = "SHG Microcredit"
            interest_apr = round(np.random.uniform(7.0, 12.0), 1)
        elif land in ["Small (1-2 ha)", "Medium/Large (>2 ha)"] and np.random.rand() < 0.65:
            credit_source = "Formal Bank / KCC"
            interest_apr = round(np.random.uniform(4.0, 9.5), 1)
        else:
            credit_source = "Informal Moneylender"
            interest_apr = round(np.random.uniform(24.0, 48.0), 1)
        total_debt = round(monthly_income * np.random.uniform(1.5, 7.5), 0)

    # Assets & Multidimensional Welfare Indicators
    pucca_house = 1 if (monthly_income > 13500 or np.random.rand() < 0.48) else 0
    lpg_active = 1 if (monthly_income > 11500 and (female_edu_yrs >= 5 or np.random.rand() < 0.55)) else 0
    sanitation_access = 1 if np.random.rand() < (0.65 + (monthly_income / 100000)) else 0
    smartphone_bank = 1 if (monthly_income > 9500 or female_edu_yrs >= 6) else 0

    # Annual Climate / Health Shock Exposure (INR)
    shock_occurred = np.random.rand() < (0.34 if region == "Southern Tribal" else 0.24)
    annual_shock_cost = round(np.random.uniform(8000, 38000), 0) if shock_occurred else 0

    rows.append({
        "Household_ID": f"HH-{i:04d}",
        "Region": region,
        "Landholding_Tier": land,
        "Household_Size": hh_size,
        "Female_Edu_Years": female_edu_yrs,
        "Primary_Occupation": occ,
        "Non_Farm_Diversified": non_farm_secondary,
        "SHG_Member": shg_member,
        "Monthly_Income_INR": monthly_income,
        "Monthly_Food_Exp_INR": monthly_food_exp,
        "Monthly_Total_Exp_INR": round(monthly_total_exp, 0),
        "Monthly_Savings_INR": monthly_savings,
        "Credit_Source": credit_source,
        "Total_Debt_INR": total_debt,
        "Interest_Rate_APR": interest_apr,
        "Pucca_House": pucca_house,
        "Clean_Cooking_LPG": lpg_active,
        "Sanitation_Access": sanitation_access,
        "Digital_Banking": smartphone_bank,
        "Annual_Shock_Loss_INR": annual_shock_cost
    })

os.makedirs("data", exist_ok=True)
df = pd.DataFrame(rows)
df.to_csv("data/rural_household_survey.csv", index=False)
print(f"Generated {len(df)} household survey records.")
