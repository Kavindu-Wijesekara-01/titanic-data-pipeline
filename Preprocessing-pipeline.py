# ============================================================
# FILE 3: preprocessing_pipeline.py
# Titanic Dataset - Feature Engineering & ML Preprocessing
# ============================================================
# මේ file එකේ තියෙන දේවල්:
#   1. Cleaned data load
#   2. Feature engineering (නව features හදනවා)
#   3. Categorical Encoding (Label + One-Hot)
#   4. Feature Scaling (StandardScaler + MinMaxScaler)
#   5. Train/Test split
#   6. Final ML-ready dataset save
#   7. Complete pipeline summary
# ============================================================
# NOTE: data_cleaning_project.py run කරලා
#       'titanic_cleaned.csv' හදාගන්න ඕනෙ.
# ============================================================

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler, LabelEncoder
from sklearn.model_selection import train_test_split

print("=" * 60)
print("STEP 1: Cleaned Data Load කිරීම")
print("=" * 60)

df = pd.read_csv('titanic_cleaned.csv')
print(f"Shape: {df.shape}")
print(f"Columns: {list(df.columns)}")

# ── 2. FEATURE ENGINEERING ───────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Feature Engineering")
print("=" * 60)
# Feature Engineering = Existing data use කරලා නව useful features හදනවා

df_fe = df.copy()

# --- Family Size ---
# sibsp = siblings/spouses aboard
# parch = parents/children aboard
# Family size = sibsp + parch + 1 (self)
df_fe['family_size'] = df_fe['sibsp'] + df_fe['parch'] + 1
print(f"'family_size' feature created: range {df_fe['family_size'].min()} to {df_fe['family_size'].max()}")

# --- Is Alone ---
# Family size 1 = alone travel
df_fe['is_alone'] = (df_fe['family_size'] == 1).astype(int)
alone_count = df_fe['is_alone'].sum()
print(f"'is_alone' feature created: {alone_count} passengers alone ({alone_count/len(df_fe)*100:.1f}%)")

# --- Age Group (Binning) ---
# Continuous age values, bins (groups) into categories
bins   = [0, 12, 18, 35, 60, 100]
labels = ['Child', 'Teen', 'YoungAdult', 'Adult', 'Senior']
df_fe['age_group'] = pd.cut(df_fe['age'], bins=bins, labels=labels)
print(f"\n'age_group' distribution:\n{df_fe['age_group'].value_counts().sort_index()}")

# --- Fare Category ---
df_fe['fare_category'] = pd.qcut(df_fe['fare'], q=4,
                                  labels=['Low', 'Medium', 'High', 'VeryHigh'])
print(f"\n'fare_category' distribution:\n{df_fe['fare_category'].value_counts()}")

# --- Title from Name ---
# Name column format: "Braund, Mr. Owen Harris"
# Title (Mr, Mrs, Miss, etc.) socially significant
if 'who' in df_fe.columns:
    # seaborn titanic dataset has 'who' column already
    print(f"\n'who' column exists: {df_fe['who'].unique()}")
else:
    print("\n'who' column not present - skipping title extraction")

print(f"\nShape after feature engineering: {df_fe.shape}")

# ── 3. COLUMN SELECTION ──────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: ML-relevant Columns Select කිරීම")
print("=" * 60)

# ML model train කරන්න relevant columns select කිරීම
# 'survived' = target variable (predict කරන්නෙ මේක)
# Drop: 'who', 'adult_male' (derived/redundant info)

keep_cols = ['survived', 'pclass', 'sex', 'age', 'fare',
             'embarked', 'family_size', 'is_alone', 'age_group', 'fare_category']

# Available columns filter
keep_cols = [c for c in keep_cols if c in df_fe.columns]
df_ml = df_fe[keep_cols].copy()

print(f"Selected {len(keep_cols)} columns: {keep_cols}")
print(f"\nShape: {df_ml.shape}")
print(f"\nData types:\n{df_ml.dtypes}")

# ── 4. CATEGORICAL ENCODING ──────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Categorical Encoding")
print("=" * 60)
# ML models numbers expect කරනවා, text expect නොකරනවා.
# Categorical values numbers into convert කිරීම = Encoding

# --- Label Encoding: Binary Categories ---
# 'sex' : male=1, female=0  (binary නිසා label encoding හොඳ)
le = LabelEncoder()
df_ml['sex_encoded'] = le.fit_transform(df_ml['sex'])
print(f"Label Encoding - 'sex': {dict(zip(le.classes_, le.transform(le.classes_)))}")

# --- One-Hot Encoding: Multi-Category ---
# 'embarked' : S, C, Q  (3 values, ordinal relationship නෑ)
# drop_first=True → dummy variable trap avoid කිරීම
embarked_dummies = pd.get_dummies(df_ml['embarked'], prefix='embarked', drop_first=True)
df_ml = pd.concat([df_ml, embarked_dummies], axis=1)
print(f"\nOne-Hot Encoding - 'embarked': New columns: {list(embarked_dummies.columns)}")

# 'age_group' - ordinal but use OHE for simplicity
age_dummies = pd.get_dummies(df_ml['age_group'], prefix='age_grp', drop_first=True)
df_ml = pd.concat([df_ml, age_dummies], axis=1)
print(f"One-Hot Encoding - 'age_group': New columns: {list(age_dummies.columns)}")

# 'fare_category'
fare_dummies = pd.get_dummies(df_ml['fare_category'], prefix='fare_cat', drop_first=True)
df_ml = pd.concat([df_ml, fare_dummies], axis=1)
print(f"One-Hot Encoding - 'fare_category': New columns: {list(fare_dummies.columns)}")

# Original categorical columns drop
df_ml = df_ml.drop(columns=['sex', 'embarked', 'age_group', 'fare_category'])
print(f"\nShape after encoding: {df_ml.shape}")

# ── 5. PREPARE X AND y ───────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Features (X) සහ Target (y) Separate කිරීම")
print("=" * 60)

# Boolean columns (True/False) → int convert
bool_cols = df_ml.select_dtypes(include='bool').columns
df_ml[bool_cols] = df_ml[bool_cols].astype(int)

# Any remaining NaN handle
df_ml = df_ml.dropna()
print(f"After dropna: {df_ml.shape}")

y = df_ml['survived']
X = df_ml.drop(columns=['survived'])

print(f"X shape: {X.shape}  (Features)")
print(f"y shape: {y.shape}  (Target - survived)")
print(f"\nX columns:\n{list(X.columns)}")
print(f"\nTarget distribution:\n{y.value_counts()}")

# ── 6. FEATURE SCALING ───────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6: Feature Scaling")
print("=" * 60)
# Scaling = different ranges ඇති features same scale එකට bring කිරීම
# age: 0-80, fare: 0-500 → model confused නොවෙන්නත්

# Scale කිරීමට numerical columns විතරයි
scale_cols = ['age', 'fare', 'family_size']
scale_cols = [c for c in scale_cols if c in X.columns]

# --- Standard Scaler ---
# Mean=0, Std=1 කරනවා
# Formula: (x - mean) / std
# Use case: Normal distribution assume කරන algorithms (Logistic Regression, SVM)
X_standard = X.copy()
std_scaler  = StandardScaler()
X_standard[scale_cols] = std_scaler.fit_transform(X_standard[scale_cols])

print("Standard Scaler (mean=0, std=1):")
print(X_standard[scale_cols].describe().round(2))

# --- MinMax Scaler ---
# 0 to 1 range එකට bring කිරීම
# Formula: (x - min) / (max - min)
# Use case: Neural networks, distance-based algorithms (KNN)
X_minmax   = X.copy()
mm_scaler  = MinMaxScaler()
X_minmax[scale_cols] = mm_scaler.fit_transform(X_minmax[scale_cols])

print("\nMinMax Scaler (range 0-1):")
print(X_minmax[scale_cols].describe().round(2))

# Standard scaled version use කරනවා final-ට
X_scaled = X_standard.copy()

# ── 7. TRAIN / TEST SPLIT ────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7: Train/Test Split")
print("=" * 60)
# Model train කරන්නෙ training data එකෙන්
# Evaluate කරන්නෙ test data එකෙන් (model කලින් දකින් නෑ)
# 80% train, 20% test - standard split

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2,
    random_state=42,     # reproducibility - same split always
    stratify=y           # survived/died ratio same in train and test
)

print(f"Training set   : {X_train.shape[0]} samples ({X_train.shape[0]/len(X_scaled)*100:.0f}%)")
print(f"Test set       : {X_test.shape[0]} samples ({X_test.shape[0]/len(X_scaled)*100:.0f}%)")

print(f"\nTrain target distribution:\n{y_train.value_counts()}")
print(f"\nTest target distribution:\n{y_test.value_counts()}")

# ── 8. SAVE FINAL DATASETS ───────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8: Final Datasets Save කිරීම")
print("=" * 60)

# Train set
train_df = X_train.copy()
train_df.insert(0, 'survived', y_train.values)
train_df.to_csv('titanic_train_ready.csv', index=False)
print(f"Saved: titanic_train_ready.csv  ({train_df.shape})")

# Test set
test_df = X_test.copy()
test_df.insert(0, 'survived', y_test.values)
test_df.to_csv('titanic_test_ready.csv', index=False)
print(f"Saved: titanic_test_ready.csv   ({test_df.shape})")

# ── 9. FULL PIPELINE SUMMARY ─────────────────────────────────
print("\n" + "=" * 60)
print("COMPLETE PIPELINE SUMMARY")
print("=" * 60)

print(f"""
RAW DATA
  Shape     : (891, 15)
  Missing   : age(177), deck(688), embarked(2)

  ↓ data_cleaning_project.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━

CLEANED DATA  [titanic_cleaned.csv]
  Missing values  : filled (age→median, embarked→mode)
  Dropped columns : deck(77% missing), embark_town, alive
  Outliers        : IQR capping (age, fare, sibsp, parch)

  ↓ exploratory_analysis.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━

EDA CHARTS  [eda_*.png]
  Univariate  : distributions (age, fare, sex, pclass...)
  Bivariate   : survival patterns by sex, class, age, fare
  Correlation : heatmap of numerical features

  ↓ preprocessing_pipeline.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━

FEATURE ENGINEERING
  family_size   = sibsp + parch + 1
  is_alone      = family_size == 1
  age_group     = pd.cut (Child/Teen/YoungAdult/Adult/Senior)
  fare_category = pd.qcut (Low/Medium/High/VeryHigh)

ENCODING
  Label Encoding : sex (binary)
  One-Hot        : embarked, age_group, fare_category

SCALING
  StandardScaler : age, fare, family_size → mean=0, std=1

TRAIN/TEST SPLIT  [80/20, stratified]
  Train: {X_train.shape[0]} samples
  Test : {X_test.shape[0]} samples

ML-READY OUTPUT
  titanic_train_ready.csv  → model train කරන්න
  titanic_test_ready.csv   → model evaluate කරන්න
""")

print("✅ File 3 (preprocessing_pipeline.py) complete!")
print("\n🎉 Full pipeline complete! Files 3 ready:")
print("   1. data_cleaning_project.py")
print("   2. exploratory_analysis.py")
print("   3. preprocessing_pipeline.py")
print("\nNext steps (optional):")
print("  → sklearn LogisticRegression / RandomForest use කරලා model train කරන්න")
print("  → accuracy, precision, recall measure කරන්න")