# ============================================================
# FILE 1: data_cleaning_project.py
# Titanic Dataset - Data Cleaning & Missing Value Handling
# ============================================================
# මේ file එකේ තියෙන දේවල්:
#   1. Dataset download කරගන්නේ කොහොමද
#   2. Missing values identify කිරීම
#   3. Missing values handle කිරීම (drop / fill)
#   4. Outliers detect කිරීම (IQR method)
#   5. Outliers handle කිරීම
#   6. Cleaned data save කිරීම
# ============================================================

import pandas as pd
import numpy as np
import os

# ── 1. DATA LOAD ─────────────────────────────────────────────
# Titanic dataset එක internet එකෙන් directly load කරගන්නවා.
# මේකට seaborn library use කරනවා - seaborn install නැත්නම්:
#   pip install seaborn
import seaborn as sns


print("STEP 1: Dataset Load කිරීම")


df = sns.load_dataset('titanic')
print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")
print("Total Cells:", df.size)
print("Dimensions:", df.ndim)
print(f"\nColumns list:\n{list(df.columns)}")



# ── 2. INITIAL OVERVIEW ──────────────────────────────────────
print("STEP 2: Data Overview")


print("\n--- first 5 rows ---")
print(df.head())

print("\n--- Data types ---")
print(df.dtypes)

print("\n--- Basic statistics (numerical columns) ---")
print(df.describe())
print(df.describe(include='object'))

# ── 3. MISSING VALUES ────────────────────────────────────────
print("STEP 3: Missing Values Analysis")


# Missing value count සහ percentage එකට එකට බලනවා
missing = pd.DataFrame({
    'Missing Count'      : df.isnull().sum(),
    'Missing Percentage' : (df.isnull().sum() / len(df) * 100).round(2)
})
missing = missing[missing['Missing Count'] > 0].sort_values('Missing Percentage', ascending=False)

print("\nMissing Values (තියෙන columns විතරක්):")
print(missing)



# ── 4. MISSING VALUES HANDLE කිරීම ──────────────────────────
print("STEP 4: Missing Values Handle කිරීම")


df_clean = df.copy()  # Original data touch නොකර copy එකේ වැඩ කරනවා

# --- 'age' column ---
# Age column එකේ ~20% missing. Median fill කරනවා.
# Mean use නොකරන්නේ outliers (ඉතා වැඩිවයස) mean skew කරන නිසා.
age_median = df_clean['age'].median()
df_clean['age'] = df_clean['age'].fillna(age_median)
print(f"'age'    : Median ({age_median})")

# --- 'embarked' column ---
# Embarked categorical. 2 rows missing. Mode (most frequent) fill.
embarked_mode = df_clean['embarked'].mode()[0]
df_clean['embarked'] = df_clean['embarked'].fillna(embarked_mode)
print(f"'embarked': Mode ('{embarked_mode}')")

# --- 'deck' column ---
# Deck column 77% missing - ඉතාම ගොඩ. Drop කරනවා.
df_clean = df_clean.drop(columns=['deck'])
print("'deck'   : 77% missing නිසා column drop කළා")

# --- 'embark_town' column ---
# embarked සමග duplicate info. Drop.
print(pd.crosstab(df_clean['embarked'], df_clean['embark_town']))
df_clean = df_clean.drop(columns=['embark_town'])
print("'embark_town': 'embarked' column duplicate නිසා drop කළා")

# --- 'alive' column ---
# 'survived' column duplicate. Drop.
print(pd.crosstab(df_clean['survived'], df_clean['alive']))
df_clean = df_clean.drop(columns=['alive'])
print("'alive'  : 'survived' column duplicate නිසා drop කළා")

# Verify: missing values ඉතිරි නැතිවෙන්නත් ඕනෙ
remaining_missing = df_clean.isnull().sum().sum()
print(f"\nMissing values: {remaining_missing}")

# ── 5. OUTLIER DETECTION (IQR METHOD) ───────────────────────
print("STEP 5: Outlier Detection - IQR Method")


# IQR method:
#   Q1 = 25th percentile
#   Q3 = 75th percentile
#   IQR = Q3 - Q1
#   Lower fence = Q1 - 1.5 * IQR
#   Upper fence = Q3 + 1.5 * IQR
#   Fence outside = Outlier

numeric_cols = ['age', 'fare', 'sibsp', 'parch']

for col in numeric_cols:
    Q1  = df_clean[col].quantile(0.25)
    Q3  = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    outliers = df_clean[(df_clean[col] < lower) | (df_clean[col] > upper)]
    print(f"\n'{col}':")
    print(f"   Q1={Q1:.2f}, Q3={Q3:.2f}, IQR={IQR:.2f}")
    print(f"   Lower fence={lower:.2f}, Upper fence={upper:.2f}")
    print(f"   Outlier count: {len(outliers)}")

# ── 6. OUTLIER HANDLE කිරීම (CAPPING) ───────────────────────
print("STEP 6: Outlier Capping (Winsorization)")


# Capping = outlier values fence value එකට set කිරීම
# Drop නොකරන්නේ - data points valuable නිසා, fare වගේ ඉහළ values
# genuine (1st class tickets) නිසා.

for col in numeric_cols:
    Q1  = df_clean[col].quantile(0.25)
    Q3  = df_clean[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    before_min = df_clean[col].min()
    before_max = df_clean[col].max()

    df_clean[col] = df_clean[col].clip(lower=lower, upper=upper)

    print(f"'{col}': [{before_min:.1f}, {before_max:.1f}] → [{df_clean[col].min():.1f}, {df_clean[col].max():.1f}]")

# ── 7. SAVE CLEANED DATA ─────────────────────────────────────
print("STEP 7: Cleaned Data Save කිරීම")


output_path = 'titanic_cleaned.csv'
df_clean.to_csv(output_path, index=False)
print(f"Saved: {output_path}")
print(f"Final shape: {df_clean.shape}")
print(f"\nFinal columns:\n{list(df_clean.columns)}")

print("\n✅ File 1 (data_cleaning_project.py) complete!")
print("   ඊළඟ step: exploratory_analysis.py run කරන්න")