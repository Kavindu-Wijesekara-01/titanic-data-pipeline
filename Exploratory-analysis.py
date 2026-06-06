# ============================================================
# FILE 2: exploratory_analysis.py
# Titanic Dataset - Exploratory Data Analysis (EDA)
# ============================================================
# මේ file එකේ තියෙන දේවල්:
#   1. Cleaned data load කිරීම
#   2. Univariate analysis (එක column එකක් බලනවා)
#   3. Bivariate analysis (columns 2ක් compare)
#   4. Correlation heatmap
#   5. Survival patterns discover කිරීම
#   6. Charts save කිරීම
# ============================================================
# NOTE: මේ file run කරන්න කලින් data_cleaning_project.py
#       run කරලා 'titanic_cleaned.csv' හදාගන්න ඕනෙ.
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Style set කිරීම
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 100

# ── 1. DATA LOAD ─────────────────────────────────────────────
print("=" * 60)
print("STEP 1: Cleaned Data Load කිරීම")
print("=" * 60)

df = pd.read_csv('titanic_cleaned.csv')
print(f"Shape: {df.shape}")
print(df.head(3))

# ── 2. UNIVARIATE ANALYSIS ───────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2: Univariate Analysis")
print("=" * 60)
# Univariate = Column එකක් isolated ව බලනවා

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
fig.suptitle('Univariate Analysis - Individual Column Distributions', fontsize=14, fontweight='bold')

# Age distribution
axes[0, 0].hist(df['age'], bins=30, color='steelblue', edgecolor='white')
axes[0, 0].set_title('Age Distribution')
axes[0, 0].set_xlabel('Age')
axes[0, 0].set_ylabel('Count')

# Fare distribution
axes[0, 1].hist(df['fare'], bins=30, color='coral', edgecolor='white')
axes[0, 1].set_title('Fare Distribution')
axes[0, 1].set_xlabel('Fare')

# Survived count
survival_counts = df['survived'].value_counts()
axes[0, 2].bar(['Died (0)', 'Survived (1)'], survival_counts.values,
               color=['#e74c3c', '#2ecc71'], edgecolor='white')
axes[0, 2].set_title('Survival Count')
axes[0, 2].set_ylabel('Count')

# Passenger class
pclass_counts = df['pclass'].value_counts().sort_index()
axes[1, 0].bar(['1st Class', '2nd Class', '3rd Class'], pclass_counts.values,
               color=['gold', 'silver', '#cd7f32'], edgecolor='white')
axes[1, 0].set_title('Passenger Class Count')

# Sex distribution
sex_counts = df['sex'].value_counts()
axes[1, 1].pie(sex_counts.values, labels=sex_counts.index,
               autopct='%1.1f%%', colors=['#3498db', '#e91e63'], startangle=90)
axes[1, 1].set_title('Sex Distribution')

# Embarked port
embarked_counts = df['embarked'].value_counts()
port_names = {'S': 'Southampton', 'C': 'Cherbourg', 'Q': 'Queenstown'}
labels = [port_names.get(k, k) for k in embarked_counts.index]
axes[1, 2].bar(labels, embarked_counts.values, color=['#9b59b6', '#1abc9c', '#e67e22'])
axes[1, 2].set_title('Embarkation Port')

plt.tight_layout()
plt.savefig('eda_univariate.png', bbox_inches='tight')
plt.close()
print("Saved: eda_univariate.png")

# ── 3. BIVARIATE ANALYSIS ────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3: Bivariate Analysis - Survival vs Other Variables")
print("=" * 60)
# Bivariate = Column 2ක් අතර relationship බලනවා

fig, axes = plt.subplots(2, 2, figsize=(12, 10))
fig.suptitle('Bivariate Analysis - Survival Patterns', fontsize=14, fontweight='bold')

# Survival rate by Sex
survival_by_sex = df.groupby('sex')['survived'].mean()
axes[0, 0].bar(survival_by_sex.index, survival_by_sex.values * 100,
               color=['#3498db', '#e91e63'], edgecolor='white')
axes[0, 0].set_title('Survival Rate by Sex')
axes[0, 0].set_ylabel('Survival Rate (%)')
for i, v in enumerate(survival_by_sex.values):
    axes[0, 0].text(i, v * 100 + 1, f'{v*100:.1f}%', ha='center', fontweight='bold')

print(f"\nSurvival rate by sex:\n{(survival_by_sex * 100).round(1)}")

# Survival rate by Passenger Class
survival_by_class = df.groupby('pclass')['survived'].mean()
axes[0, 1].bar(['1st Class', '2nd Class', '3rd Class'],
               survival_by_class.values * 100,
               color=['gold', 'silver', '#cd7f32'], edgecolor='white')
axes[0, 1].set_title('Survival Rate by Passenger Class')
axes[0, 1].set_ylabel('Survival Rate (%)')
for i, v in enumerate(survival_by_class.values):
    axes[0, 1].text(i, v * 100 + 1, f'{v*100:.1f}%', ha='center', fontweight='bold')

print(f"\nSurvival rate by class:\n{(survival_by_class * 100).round(1)}")

# Age distribution by Survival (overlapping histograms)
survived     = df[df['survived'] == 1]['age']
not_survived = df[df['survived'] == 0]['age']
axes[1, 0].hist(not_survived, bins=25, alpha=0.6, color='#e74c3c', label='Died', edgecolor='white')
axes[1, 0].hist(survived,     bins=25, alpha=0.6, color='#2ecc71', label='Survived', edgecolor='white')
axes[1, 0].set_title('Age Distribution by Survival')
axes[1, 0].set_xlabel('Age')
axes[1, 0].legend()

# Fare by Survival (box plot)
df_box = [df[df['survived'] == 0]['fare'], df[df['survived'] == 1]['fare']]
axes[1, 1].boxplot(df_box, labels=['Died', 'Survived'], patch_artist=True,
                   boxprops=dict(facecolor='lightblue'),
                   medianprops=dict(color='navy', linewidth=2))
axes[1, 1].set_title('Fare Distribution by Survival')
axes[1, 1].set_ylabel('Fare')

plt.tight_layout()
plt.savefig('eda_bivariate.png', bbox_inches='tight')
plt.close()
print("\nSaved: eda_bivariate.png")

# ── 4. CORRELATION HEATMAP ───────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4: Correlation Heatmap")
print("=" * 60)
# Correlation = numerical columns අතර relationship strength
#   +1 = strong positive (එකක් up → අනිකත් up)
#   -1 = strong negative (එකක් up → අනිකත් down)
#    0 = no relationship

# Numerical columns select
num_cols = ['survived', 'pclass', 'age', 'sibsp', 'parch', 'fare']
corr_matrix = df[num_cols].corr()

print("\nCorrelation Matrix:")
print(corr_matrix.round(2))

fig, ax = plt.subplots(figsize=(8, 6))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Upper triangle hide
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
            mask=mask, ax=ax, vmin=-1, vmax=1,
            linewidths=0.5, linecolor='white',
            annot_kws={'size': 10})
ax.set_title('Correlation Heatmap\n(Numerical Features)', fontsize=13, fontweight='bold')

plt.tight_layout()
plt.savefig('eda_correlation.png', bbox_inches='tight')
plt.close()
print("Saved: eda_correlation.png")

# ── 5. KEY INSIGHTS SUMMARY ──────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5: Key Insights Summary")
print("=" * 60)

total        = len(df)
survived_pct = df['survived'].mean() * 100
female_surv  = df[df['sex'] == 'female']['survived'].mean() * 100
male_surv    = df[df['sex'] == 'male']['survived'].mean()   * 100
class1_surv  = df[df['pclass'] == 1]['survived'].mean() * 100
class3_surv  = df[df['pclass'] == 3]['survived'].mean() * 100
avg_age_surv = df[df['survived'] == 1]['age'].mean()
avg_age_died = df[df['survived'] == 0]['age'].mean()

print(f"""
📊 Titanic Dataset Insights:
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Total passengers   : {total}
Overall survival   : {survived_pct:.1f}%

Gender insight:
  Female survival  : {female_surv:.1f}%
  Male survival    : {male_surv:.1f}%
  → Women survival rate ගොඩක් ඉහළ (Women & Children First policy)

Class insight:
  1st class survival: {class1_surv:.1f}%
  3rd class survival: {class3_surv:.1f}%
  → Higher class = better survival chance

Age insight:
  Average age survived: {avg_age_surv:.1f}
  Average age died    : {avg_age_died:.1f}
  → Younger passengers slightly better survival

Correlation insight:
  pclass & fare strongly negative correlated (-0.55 approx)
  → Higher class = lower class number = higher fare ✓
""")

print("✅ File 2 (exploratory_analysis.py) complete!")
print("   ඊළඟ step: preprocessing_pipeline.py run කරන්න")