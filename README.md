# Student Dropout Early-Warning Predictor

**Live app:** [student-dropout-predictor.streamlit.app](https://student-dropout-predictor-cajszrxgjz7yczwgbjtvkz.streamlit.app/) (the free hosting may take a moment to wake up) | Tools: Python, scikit-learn, LightGBM, SHAP, Streamlit

> **Key finding:** Using only data available at the end of the first semester, the model catches **86% of students who go on to drop out** (245 of 284 in a held-out test set) with a precision of 68%. The first-semester pass rate and unpaid tuition fees are the strongest warning signs.

![App: single student prediction](reports/figures/app_single_student.png)

## Problem

Roughly one in three students in this dataset drops out. A counsellor can only support so many students, so the goal is a ranked list of students who are most likely to leave, produced early enough (end of the first semester) to act before the second semester, with a reason for each flag.

## Data

- **Source:** [Predict Students' Dropout and Academic Success](https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success) (UCI Machine Learning Repository, Realinho et al.), students from a Portuguese higher-education institution.
- **Size:** 4,424 students, 36 features (admission, demographic, financial, economic and first/second-semester academic data) and a 3-class outcome (Graduate 49.9%, Dropout 32.1%, Enrolled 17.9%).
- **Quality:** no missing values and no duplicate rows.
- **Target used here:** binary, Dropout (1) against Not dropout (0), 32.1% positive.

## Problem framing

| Decision | Choice | Reason |
|---|---|---|
| Main metric | **Recall** for dropouts, supported by precision, F1, ROC-AUC and PR-AUC | Missing an at-risk student costs more than a false alarm. Accuracy is misleading (predicting "no dropout" for everyone is 68% accurate) |
| Leakage control | Two models: **Early warning** (admission, background, finance and first-semester data) and **Full** (adds second-semester data) | Second-semester results arrive too late to prevent a dropout |
| Evaluation | Stratified 80/20 split (3,539 train, 885 test), 5-fold cross-validation on the training set only | The test set was used once, for the final evaluation |

## What the data shows

| Factor | Dropout rate |
|---|---|
| Tuition fees **not** up to date (528 students) | **86.6%** (against 24.7% when up to date) |
| Passed **0** units in semester 1 (718 students) | **79.4%** (against 7.4% when 7 to 8 units passed) |
| No scholarship | 38.7% (against 12.2% for scholarship holders) |
| Outstanding debt | 62.0% (against 28.3%) |
| Aged 26 to 30 at enrollment | 59.8% (against 21.0% for ages 19 or under) |
| Men | 45.1% (against 25.1% for women) |

First- and second-semester grades and approved units have the strongest correlations with dropout (-0.57 to -0.48), followed by fees up to date (-0.43). These are associations, not causes: unpaid fees may signal financial stress rather than cause it.

![Dropout rate by fees up to date](reports/figures/dropout_by_fees_up_to_date.png)

## Approach

1. **Features:** engineered the first-semester pass rate (approved divided by enrolled units) and, for the Full model, the second-semester pass rate and grade change. Rare categories (under 2%) are grouped, nominal columns are one-hot encoded and numeric columns scaled, all inside a scikit-learn `Pipeline` fitted on training data only.
2. **Imbalance:** class weights. SMOTE (applied inside the cross-validation folds) gave PR-AUC within 0.007 of class weights, so the simpler method was kept.
3. **Models:** compared a Dummy baseline, Logistic Regression, Decision Tree, Random Forest, XGBoost and LightGBM with 5-fold stratified cross-validation, then tuned LightGBM and XGBoost with randomised search (PR-AUC as the objective).
4. **Threshold:** the decision threshold (0.335) was chosen from out-of-fold training predictions to reach about 85% recall, so the test set played no part in tuning.
5. **Explainability:** SHAP values for global drivers and for individual students.
6. **App:** a Streamlit app with a single-student form, a batch CSV upload and a SHAP explanation for each prediction.

## Model comparison (5-fold cross-validation, training data)

| Model | Early recall | Early PR-AUC | Full recall | Full PR-AUC |
|---|---|---|---|---|
| Dummy (baseline) | 0.000 | 0.321 | 0.000 | 0.321 |
| Logistic Regression | 0.790 | 0.853 | 0.808 | 0.877 |
| Decision Tree | 0.741 | 0.770 | 0.759 | 0.785 |
| Random Forest | 0.749 | 0.845 | 0.770 | 0.871 |
| XGBoost | 0.770 | 0.854 | 0.792 | 0.877 |
| LightGBM | 0.766 | 0.856 | 0.792 | 0.876 |

Scores are at the default 0.5 threshold and were computed before Gender was removed. The top models are within about 0.003 PR-AUC, less than the fold-to-fold variation (about 0.01), and Logistic Regression nearly ties the boosted trees, so the available features, not the algorithm, limit performance. Tuning added only about 0.003 to 0.004 PR-AUC. LightGBM was chosen for speed and SHAP support.

## Final results (held-out test set, 885 students)

| | Early warning (30 features) | Full (38 features) |
|---|---|---|
| Threshold | 0.335 | 0.338 |
| **Recall** | **0.863** (245 of 284 dropouts caught) | 0.901 (256 of 284) |
| Precision | 0.677 | 0.734 |
| F1 | 0.759 | 0.809 |
| ROC-AUC | 0.914 | 0.939 |
| PR-AUC | 0.880 | 0.911 |
| False alarms | 117 | 93 |

The Early warning model flags about 41% of students. Waiting for second-semester data catches 11 more dropouts and produces 24 fewer false alarms (about 21% fewer), but a semester later, so the Early warning model is the one deployed. Cross-validated recall (0.850) and test recall (0.863) agree, so the threshold carried over to unseen students. With 284 dropouts in the test set, recall could differ by a few points on another sample.

![Final test evaluation](reports/figures/final_test_evaluation.png)

## Explainability (SHAP)

![SHAP summary](reports/figures/shap_summary.png)

| Rank | Feature | Mean \|SHAP\| |
|---|---|---|
| 1 | First-semester pass rate | 1.065 |
| 2 | Tuition fees up to date | 0.440 |
| 3 | Age at enrollment | 0.325 |
| 4 | Course | 0.210 |
| 5 | First-semester grade | 0.198 |
| 6 | Scholarship holder | 0.165 |

The pass rate is more than twice as influential as any other feature, and the engineered ratio outranks the raw approved and enrolled counts. Each prediction in the app comes with a waterfall plot showing which factors raised or lowered that student's score.

| Flagged student | Low-risk student |
|---|---|
| ![High risk waterfall](reports/figures/shap_waterfall_high_risk.png) | ![Low risk waterfall](reports/figures/shap_waterfall_low_risk.png) |

## Fairness

Gender was **removed** from the model after a cross-validated check on training data showed almost no accuracy cost (PR-AUC 0.858 to 0.853, within noise; precision at 85% recall 0.647 to 0.654). On the test set this narrowed the false-alarm gap between men and women from 14.5 to 6.4 percentage points.

| Gender | Dropout rate | Recall | False alarm rate |
|---|---|---|---|
| Female | 24.5% | 0.848 | 17.6% |
| Male | 45.5% | 0.877 | 24.0% |

| Age group | Students | Recall | False alarm rate |
|---|---|---|---|
| 19 or under | 412 | 0.762 | 14.9% |
| 20 to 22 | 184 | 0.729 | 15.4% |
| 23 to 25 | 74 | 1.000 | 41.7% |
| 26 to 30 | 78 | 0.935 | 25.0% |
| over 30 | 137 | 0.962 | 33.3% |

Age is kept because it is a strong predictor, but the model misses about one in four dropouts aged 22 or under and gives older students more false alarms. Some of the remaining gender gap reflects real differences in dropout rates and features correlated with gender. **A student who is not flagged is not necessarily safe.**

## Recommended actions

| Risk driver | Intervention | Owner |
|---|---|---|
| Low first-semester pass rate, grade or approved units | Remedial classes, mentor assignment, early alert after the first assessments | Academic counsellor |
| Fees not up to date, outstanding debt | Fee reminder, payment plan, early conversation about financial difficulty | Accounts office |
| No scholarship | Scholarship and financial-aid advice | Financial aid |
| Older age at enrollment | Flexible schedules, peer support groups | Student support |

Course, unemployment rate and similar background features carry signal but cannot be changed by counsellors, so they are used for prioritising outreach, not as interventions.

## Limitations

- Data comes from one institution and period. Results may not transfer to other schools.
- All findings are associations, not causes.
- Risk scores are not calibrated probabilities, because class weights shift them upward. The app shows a risk score and band, not a probability.
- Error rates differ by age group (see Fairness). The tool should prompt an offer of support, never a judgement about a student.
- Hyperparameters were tuned with Gender still included. Removing it afterwards used the same settings.
- The recommended interventions have not been tested with a real intervention or A/B test.

## How to run

1. Create the environment:
   ```
   conda create -n dropout python=3.11 -y
   conda activate dropout
   pip install -r requirements.txt
   pip install xgboost imbalanced-learn seaborn jupyter
   ```
2. Run the notebooks in order: `01_problem_framing`, `02_eda`, `03_feature_engineering`, `04_modelling`, `05_tuning` (saves the model), `06_shap`, `07_app_assets`.
3. Start the app from the project folder:
   ```
   streamlit run app/app.py
   ```

## Repository structure

```
student-dropout-predictor/
├── app/                 app.py, sample_students.csv
├── data/
│   ├── raw/             data.csv
│   └── processed/       train.csv, test.csv
├── models/              dropout_model.pkl, app_defaults.json
├── notebooks/           01 to 07
├── reports/             model_comparison_cv.csv, final_test_results.csv, shap_importance.csv
│   └── figures/
├── src/features.py      feature engineering and preprocessing
├── requirements.txt
└── README.md
```

## Tech stack

Python 3.11, pandas, NumPy, scikit-learn (Pipeline, ColumnTransformer), LightGBM, XGBoost, imbalanced-learn, SHAP, matplotlib, seaborn, Streamlit, Git and GitHub.
