# 🚢 titanic-data-pipeline

> End-to-end data cleaning and preprocessing pipeline on the Titanic dataset — missing values, outlier capping, EDA, encoding, scaling, and train/test split using pandas and scikit-learn.

![Python](https://img.shields.io/badge/Python-3.8%2B-3776AB?style=flat&logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-2.x-150458?style=flat&logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?style=flat&logo=scikit-learn&logoColor=white)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13.x-4C72B0?style=flat)

---

## 📁 Project Structure

```
titanic-data-pipeline/
│
├── data_cleaning_project.py      # Step 1 — missing values + outlier handling
├── exploratory_analysis.py       # Step 2 — EDA charts and insights
├── preprocessing_pipeline.py     # Step 3 — encoding, scaling, train/test split
│
├── titanic_cleaned.csv           # output of step 1 (generated on run)
├── titanic_train_ready.csv       # ML-ready training set (generated on run)
├── titanic_test_ready.csv        # ML-ready test set (generated on run)
│
└── README.md
```

---

## ⚙️ Setup

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

## ▶️ How to Run

Run the scripts **in order** — each one builds on the previous output.

```bash
python data_cleaning_project.py
python exploratory_analysis.py
python preprocessing_pipeline.py
```

---

## 🔄 Pipeline

```
Raw Data (891 × 15)
        │
        ▼  data_cleaning_project.py
        Missing values handled + Outliers capped
        → titanic_cleaned.csv
        │
        ▼  exploratory_analysis.py
        EDA charts generated (univariate, bivariate, correlation)
        → eda_univariate.png
        → eda_bivariate.png
        → eda_correlation.png
        │
        ▼  preprocessing_pipeline.py
        Feature engineering → Encoding → Scaling → Split
        → titanic_train_ready.csv  (712 rows)
        → titanic_test_ready.csv   (179 rows)
```

---

## 📊 What This Project Covers

| Step | Topic | Method |
|------|-------|--------|
| 1 | Missing values | Median fill, Mode fill, Column drop |
| 2 | Outlier detection | IQR method |
| 3 | Outlier handling | Winsorization (clip to fence) |
| 4 | EDA | Univariate, Bivariate, Correlation heatmap |
| 5 | Feature engineering | Family size, Is-alone, Age groups, Fare bins |
| 6 | Encoding | Label Encoding, One-Hot Encoding |
| 7 | Scaling | StandardScaler, MinMaxScaler |
| 8 | Train/Test split | 80/20 stratified split |

---

## 🔍 Key Findings

- 👩 Female survival rate **74%** vs male **19%** — *"women and children first"* policy
- 🎩 1st class survival **63%** vs 3rd class **24%** — strong class-based gap
- 💰 `pclass` and `fare` correlation **−0.55** — higher class = higher fare

---

## 🛠️ Tech Stack

| Library | Purpose |
|---------|---------|
| `pandas` | Data loading, cleaning, transformation |
| `numpy` | Numerical operations |
| `matplotlib` / `seaborn` | Visualizations |
| `scikit-learn` | Encoding, scaling, train/test split |