#  Heart Disease Prediction
> Super AI Engineer Season 6 — Level 1, 5 Domains Hackathon | **Top 59/378**

A machine learning project for predicting history of heart disease or attack using structured health data. This notebook explores multiple approaches to handle class imbalance and compares several ensemble models to maximize F0.5 score.

---

## 📌 Problem Statement

Binary classification task: predict whether a patient has a **History of Heart Disease or Attack** based on health-related features.

- **Target:** `History of HeartDisease or Attack` (Yes / No)
- **Metric:** F-beta score (β = 0.5, macro average)

---

## 🔧 Approach

### Data Preprocessing
- Label Encoding for categorical features
- Train/Eval split (80/20)

### Handling Class Imbalance
Three strategies were compared:
| Strategy | Description |
|---|---|
| Downsampling | Reduce majority class to match minority |
| SMOTE | Synthetic Minority Oversampling Technique |
| SMOTE-Tomek | SMOTE combined with Tomek Links cleaning |

### Models
- `RandomForestClassifier`
- `LightGBM`
- `XGBoost`
- `CatBoost`

### Feature Selection
Used built-in feature importance from Random Forest to select **Top-K most relevant features**.

---

## 📦 Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn imbalanced-learn lightgbm xgboost catboost
```

---

## 🚀 Usage

1. Download the dataset from the competition page and place it at:
```
data/
└── raws/
    ├── train.csv
    ├── test.csv
    └── sample_submission.csv
```

2. Run the notebook:
```bash
jupyter notebook Heart_Disease_Prediction.ipynb
```

---

## 📁 Project Structure

```
├── data/
│   ├── raws/          # Raw competition data
│   └── process/       # Preprocessed files (SMOTE outputs)
├── Heart_Disease_Prediction.ipynb
└── README.md
```

---

## 🏆 Result

- **Rank:** Top 59 out of 378 teams
- **Competition:** Super AI Engineer SS6 — 5 Domains Hackathon
