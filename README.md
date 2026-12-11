# Customer Churn Prediction (Telecom)

A machine learning project that predicts which telecom customers are likely to leave (churn), explains **why they leave**, and ranks customers so a retention team knows **who to contact first**. It compares Logistic Regression, Random Forest and Gradient Boosting.

## Contents
1. [Problem](#1-problem)
2. [Dataset](#2-dataset)
3. [Project workflow](#3-project-workflow)
4. [Data cleaning and exploration](#4-data-cleaning-and-exploration)
5. [Preprocessing pipeline](#5-preprocessing-pipeline)
6. [Models used and how they work](#6-models-used-and-how-they-work)
7. [How the models are evaluated](#7-how-the-models-are-evaluated)
8. [Choosing the threshold](#8-choosing-the-threshold)
9. [Business view: who to contact first](#9-business-view-who-to-contact-first)
10. [What drives churn](#10-what-drives-churn)
11. [Results](#11-results)
12. [How to run](#12-how-to-run)
13. [Project structure](#13-project-structure)
14. [Limitations](#14-limitations)
15. [Future work](#15-future-work)

---

## 1. Problem
Predict whether a telecom customer will leave (yes/no) from their contract, tenure, internet service, charges and payment details. This is a **binary classification** task.

The two mistakes do not cost the same:
- **Missed churner (false negative):** the customer leaves and the company loses revenue. This is the costly error.
- **Unnecessary offer (false positive):** a customer who would have stayed gets a retention offer. This is a small cost.

So the project focuses on **recall** (catching churners) as well as **ROC-AUC** (ranking customers by risk).

## 2. Dataset
Telco Customer Churn (`telco_churn.csv`): 7,043 customers, 19 input columns and the target `Churn`. About **26.5%** of customers churned, so the classes are imbalanced.

| Group | Columns |
|---|---|
| Customer | gender, SeniorCitizen, Partner, Dependents, tenure |
| Services | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| Account | Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| **Target** | **Churn** (Yes / No) |

## 3. Project workflow
```
Load data
   |
Clean: drop customerID, fix TotalCharges, encode Churn as 1/0
   |
Explore: churn by contract, internet service, tenure
   |
Split: 80% train (5,634) / 20% test (1,409), stratified
   |
Preprocessing pipeline:
   numbers  -> median imputation -> scaling
   category -> one-hot encoding
   |
Train 3 models: Logistic Regression, Random Forest, Gradient Boosting
   |
5-fold cross-validation on training data -> pick best model
   |
Test set: ROC-AUC and ROC curve
   |
Choose threshold on training data (target recall 85%)
   |
Confusion matrix + classification report
   |
Rank customers by risk (top 20%) + feature importance
```

## 4. Data cleaning and exploration
- **`customerID`** is only an identifier, so it is dropped. It would add noise, not signal.
- **`TotalCharges`** is stored as text because 11 new customers have a blank value. It is converted to numbers, and the blanks become missing values that are filled later inside the pipeline.
- **`Churn`** is converted from Yes/No to 1/0.

**What the exploration shows**

| Group | Churn rate |
|---|---|
| Month-to-month contract | 42.7% |
| One-year contract | 11.3% |
| Two-year contract | 2.8% |
| Fibre optic internet | 41.9% |
| DSL internet | 19.0% |
| No internet service | 7.4% |
| Tenure 0 to 6 months | 52.9% |
| Tenure 48 to 72 months | 9.5% |

New customers on flexible contracts with fibre optic internet are the most likely to leave.

## 5. Preprocessing pipeline
Everything is inside one pipeline, so each step learns only from training data and the test set never leaks in.
- **Median imputation** fills missing numbers.
- **Scaling** (StandardScaler) puts numbers on the same scale. Logistic Regression needs this.
- **One-hot encoding** turns text columns (like Contract) into separate 0/1 columns.

## 6. Models used and how they work

### Logistic Regression (baseline)
Combines all features into one score using weights, then squeezes it into a probability between 0 and 1. It is fast and **easy to explain**: each weight shows how a feature pushes churn risk up or down.
- `class_weight='balanced'` gives the rarer churner class more weight.
- **Weakness:** it can only learn straight-line effects.

### Random Forest (300 trees)
Builds many decision trees, each on a random sample of customers and a random subset of features. Every tree votes and the forest averages the votes into a probability.
- `n_estimators=300`, `min_samples_leaf=5` (stops trees memorising single customers), `class_weight='balanced'`.
- **Strength:** captures non-linear patterns and interactions.
- **Weakness:** harder to explain than logistic regression.

### Gradient Boosting (HistGradientBoostingClassifier)
Builds trees **one after another**, where each new tree corrects the mistakes of the earlier ones. It is often the most accurate on tabular data, but here the signal is mostly simple, so it did not beat the simpler models.

### Why compare three models
A simple model that performs as well as complex ones is usually the better choice, because it is easier to explain, faster and less likely to overfit.

## 7. How the models are evaluated
| Metric | Meaning | Why it matters here |
|---|---|---|
| **ROC-AUC** | How well the model ranks churners above stayers (0.5 = random, 1.0 = perfect) | Independent of any single threshold |
| **Recall** | Of all real churners, how many were caught | Missed churners are the costly error |
| **Precision** | Of all customers flagged, how many really churn | Shows the cost of unnecessary offers |
| **Confusion matrix** | Counts of true/false positives and negatives | Shows exactly where mistakes happen |

**Accuracy is not the main metric.** About 73.5% of customers stay, so a model that always says "stays" would score 73.5% accuracy and catch no churners.

**Cross-validation (5 folds):** the training data is split into 5 parts. A model trains on 4 and is checked on the 5th, rotating five times. The mean and spread show how stable the model is.

## 8. Choosing the threshold
A model outputs a probability. The default rule "churn if probability is at least 0.5" is not ideal when missed churners cost more.

1. Get **out-of-fold** probabilities on the training set (predictions for customers the model did not train on).
2. Find the highest threshold that still gives at least **85% recall**. This gave **0.424**.
3. Apply it to the test set and compare with 0.5.

The threshold is chosen on training data only, so the test result is not inflated.

## 9. Business view: who to contact first
Customers are sorted by predicted churn probability. Contacting only the **top 20% riskiest customers reaches 49% of all churners**, compared with about 20% by contacting customers at random. That is roughly 2.5 times better, for the same effort.

## 10. What drives churn
**Permutation importance** shuffles one column in the test set and measures how much ROC-AUC drops. A big drop means the model relied on that feature.

| Rank | Feature | AUC drop |
|---|---|---|
| 1 | tenure | 0.150 |
| 2 | InternetService | 0.042 |
| 3 | Contract | 0.040 |
| 4 | MonthlyCharges | 0.039 |

Tenure is by far the strongest driver. Early months are the highest-risk period.

## 11. Results

| Model | CV ROC-AUC | Test ROC-AUC |
|---|---|---|
| **Logistic Regression** | **0.846 +/- 0.012** | **0.841** |
| Random Forest | 0.845 +/- 0.009 | 0.840 |
| Gradient Boosting | 0.837 +/- 0.008 | 0.833 |

Logistic Regression was selected because it scored highest in cross-validation and is the easiest to explain.

**Effect of the threshold (test set: 1,409 customers, 374 churners)**

| Threshold | Recall | Precision | Missed churners | Unnecessary offers |
|---|---|---|---|---|
| 0.5 (default) | 0.78 | 0.50 | 81 | 288 |
| 0.424 (chosen) | **0.84** | 0.47 | **58** | 350 |

Lowering the threshold catches **23 more churners** but adds **62 more unnecessary offers**. This trade is worthwhile when a lost customer costs more than an offer.

Numbers can shift slightly with different library versions.

## 12. How to run
```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook customer_churn.ipynb
```
Select the `.venv` kernel and run all cells. `telco_churn.csv` must be in the **same folder** as the notebook. The run creates a `plots` folder with 4 images.

## 13. Project structure
```
customer-prediction/
├── customer_churn.ipynb   # full project: code, plots, outputs
├── telco_churn.csv        # dataset
├── requirements.txt       # Python libraries
├── plots/                 # saved figures
├── .gitignore
└── README.md
```

## 14. Limitations
- One telecom dataset, with no time dimension, so it cannot show how behaviour changes month by month.
- No external validation.
- No cost figures for retention offers, so the threshold is a recall target and not a profit optimum.
- Probabilities are not calibrated, so 0.6 does not literally mean a 60% chance.
- The model shows association, not cause. Short tenure predicts churn but does not prove why customers leave.
- Educational project only.

## 15. Future work
- Tune Random Forest and Gradient Boosting with `GridSearchCV`.
- Add a cost-based threshold using the cost of an offer against the value of a saved customer.
- Calibrate probabilities with `CalibratedClassifierCV`.
- Explain single customers with SHAP values.
- Try XGBoost or LightGBM.
- Build a Streamlit app that scores a customer and suggests an action.
