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


pip install pandas numpy matplotlib seaborn scikit-learn

python data_cleaning_project.py
python exploratory_analysis.py
python preprocessing_pipeline.py

Raw Data (891 × 15)
        │
        ▼ data_cleaning_project.py
Missing values handled + Outliers capped
→ titanic_cleaned.csv
        │
        ▼ exploratory_analysis.py
EDA charts generated (univariate, bivariate, correlation)
→ eda_univariate.png, eda_bivariate.png, eda_correlation.png
        │
        ▼ preprocessing_pipeline.py
Feature engineering → Encoding → Scaling → Split
→ titanic_train_ready.csv (712 rows)
→ titanic_test_ready.csv  (179 rows)