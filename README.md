# Smoking and Drinking Status Prediction from Health Checkup Data

Binary classification of whether a person **drinks alcohol** and whether they are a **current smoker**, using routine body measurements and blood/urine test results from a 50,000-record health screening dataset.

## Overview

Can lifestyle habits be inferred from a standard medical checkup? This project trains KNN, SVM and Random Forest models to predict two separate targets:

1. **Drinking** (`DRK_YN`): drinker or not
2. **Smoking** (`SMK_stat_type_cd`): current smoker or not

## Dataset

- **Size:** 50,000 records, 25 columns
- **Targets:**
  - `DRK_YN`: Y/N, nearly balanced (25,112 N vs 24,888 Y)
  - `SMK_stat_type_cd`: 1 = never smoked, 2 = quit, 3 = current smoker. Converted to binary (**current smoker = 1**, everyone else = 0), giving about 22% positives.
- **Features:** `sex`, `age`, `height`, `weight`, `waistline`, `sight_left/right`, `hear_left/right`, `SBP`, `DBP`, `BLDS` (blood sugar), `tot_chole`, `HDL_chole`, `LDL_chole`, `triglyceride`, `hemoglobin`, `urine_protein`, `serum_creatinine`, `SGOT_AST`, `SGOT_ALT`, `gamma_GTP`
- **Dropped:** `clinical_visit_count` (entirely empty)


## Exploratory Findings

- Smoking differs sharply by sex in this data: about **37.6% of males** are current smokers versus about **3.3% of females** (9,970 of 26,493 vs 783 of 23,507).
- Among females, 22,149 have never smoked, while among males the split is roughly even across never / former / current.
- A correlation heatmap was used to inspect relationships between features and targets.

## Approach

1. **Cleaning:** removed the empty column; encoded `sex` and `DRK_YN` as 0/1; binarized smoking status.
2. **Split:** 70/30 train/test (`random_state=42`).
3. **Imbalance handling:** `RandomOverSampler` on the training set (matters mostly for the smoking target).
4. **Scaling:** `StandardScaler` fit on the resampled training data and applied to the test data.
5. **Modeling and evaluation:** accuracy, precision, recall, F1 and confusion matrices for each model and target.

## Models

- K-Nearest Neighbors (k = 35)
- Support Vector Machine (RBF kernel)
- Random Forest

## Results

Test set: 15,000 samples.

### Drinking prediction

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN | 0.706 | 0.69 | 0.74 | 0.71 |
| SVM | 0.718 | 0.70 | 0.74 | 0.72 |
| **Random Forest** | **0.721** | 0.72 | 0.72 | 0.72 |

### Smoking prediction (current smoker)

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN* | 0.631 | 0.36 | 0.88 | 0.51 |
| SVM | 0.706 | 0.42 | 0.88 | 0.56 |
| **Random Forest** | **0.795** | 0.53 | 0.44 | 0.48 |

Precision, recall and F1 are for the positive class (drinker / current smoker).

**Takeaways**

- Drinking is moderately predictable (about 72%), and all three models perform similarly.
- Smoking is harder. Random Forest has the best accuracy, but SVM has far better recall (0.88 vs 0.44) and the best F1 on the smoker class. Which one is "better" depends on whether missing a smoker or falsely flagging one is the costlier mistake.
- Accuracy alone is misleading for smoking because the classes are imbalanced, so look at recall and F1 as well.

## Limitations

- **KNN smoking result:** in the notebook, the KNN smoking predictions reuse the model and scaler trained for drinking, so that row is not a valid result. Re-train KNN on the smoking data (`X_train_standardized_smoke`, `y_train_resampled_smoke`) to fix it.
- Confusion-matrix plots use placeholder axis labels (`B`, `M`); they should read `No` / `Yes`.
- The mean-imputation step has no effect, because the only column with missing values was dropped.
- No cross-validation or hyperparameter tuning was done.
- Labels are self-reported habits, so some noise is expected.

## Getting Started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
jupyter notebook Smoking_Drinking_Classification.ipynb
```

The notebook was written for Google Colab and mounts Google Drive to load the CSV. To run locally, remove the `drive.mount` cell and change the path, e.g. `df = pd.read_csv("data/smoking_drinking_dataset.csv")`.

## Project Structure

```
├── Smoking_Drinking_Classification.ipynb   # EDA, preprocessing, modeling
├── data/                                   # dataset (add here)
└── README.md
```

## Possible Improvements

- Gradient boosting (XGBoost / LightGBM) and hyperparameter search
- Threshold tuning and PR curves for the smoking target
- Feature importance / SHAP to see which markers (e.g. `gamma_GTP`, `sex`, `hemoglobin`) drive predictions
- Cross-validation for more stable estimates

## Disclaimer

This is an educational project and is not intended for medical or insurance decisions.
