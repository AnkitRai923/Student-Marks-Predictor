<div align="center">

# Student Marks Predictor

### Creator information

Edit `creator_info.json` to populate the **About the creator** button in the
top-right of the app. For example, enter your name, city or region, college
and current year of study in the four fields. The values are visible to anyone
who can access the app, so include only information you want to share.

CSV training controls are available under **Advanced settings** in the
top-right corner.

## Multiple subjects

The Streamlit app predicts a final grade, pass/fail result, and pass and fail
probabilities separately for each selected subject. The subject list includes
Math, Physics, Mechanics, Programming, Indian Knowledge System, Electrical,
Chemistry, Electronics, Communication and Environmental.

Math uses bundled UCI historical records. The other nine subjects have models
trained on 1,500 synthetic records per subject. These records are simulated
using assumed relationships between grades, study time, absences, failures and
support. The same assumptions are used for each subject. Synthetic models
provide a working demonstration, and their probabilities have not been
validated on real students. The app labels the model source in its results.
Historical records supplied for a subject take precedence over its demo model.

The generated records are in `data/synthetic/subject_records.csv` and the
trained demo models are in `models/synthetic_subject_models.joblib`. Regenerate
both with `python -m src.train_demo_subjects`. Model information reports
holdout metrics on the corresponding data source. Synthetic holdout accuracy
does not measure accuracy on real students.

Run the app with:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Select subjects, enter the student's details and the grades and absences for
each subject, then select **Predict selected subjects**. The pass cutoff is
40/100 (inclusive), defined in `src/constants.py`. Probabilities are estimates from
historical records and should not be used as the sole basis for decisions.

### Add a subject

1. Download the CSV template from the app sidebar.
2. Fill it with historical records, using one row per student and subject.
   Use the same subject name on each row. Each subject needs at least 20 rows,
   including at least 5 passes and 5 fails.
3. Enter first and second period grades on a 0–20 scale and `final_score` on a
   0–100 scale. The sidebar lists accepted categorical values.
4. Upload the CSV and select **Train uploaded subjects**. The new subjects
   appear in the subject selector for the current session.

For permanent local subjects, save the same CSV as
`data/raw/subject_records.csv` and restart the app. Subjects with matching
names replace the corresponding bundled subjects. Uploaded records stay in the
current session and are not saved to the project. Use anonymized records.

The app displays holdout accuracy and Brier score under **Model information**.
Lower Brier scores indicate better probability predictions. Small datasets can
produce unstable evaluations. The existing training command below remains
available for the original Math model workflow.

### Education difficulty scenarios

The Student details section offers an optional assumed difficulty adjustment.
The default scenario subtracts points on the 0–100 scale from the baseline
grade estimate as the selected year advances. Edit `EDUCATION_DIFFICULTY` in
`src/subject_prediction.py` to change these assumptions. The pass cutoff stays
at 40/100.

Scenario probabilities use the model's held-out grade errors with the
assumed adjustment. The adjustment has not been measured from real education
levels and the scenario probabilities are unvalidated. Grades from a
student's current level may already reflect its difficulty. Disable the
education difficulty adjustment with the checkbox. Lecture understanding
still affects the scenario estimate.

Each subject also has a **Lecture understanding (%)** slider. The scenario
assumes a home-study target of 2 hours per week at 100% understanding and
10 hours at 0%. Study below the target incurs an assumed grade penalty of
up to 10 points. Study-time categories use representative hours, and the
baseline model uses the 2–5 hour category to avoid counting study twice.
The relationship is illustrative and has not been validated on real students.
Family support is omitted from the interface;
existing models impute their training-set most frequent value for that field.

Run the subject tests with `python -m unittest discover -s tests`.

Production-style machine learning project for predicting student final exam scores and pass/fail outcomes.

![Python](https://img.shields.io/badge/Python-3.12%2B-blue)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-orange)
![Streamlit](https://img.shields.io/badge/App-Streamlit-red)
![License](https://img.shields.io/badge/License-MIT-green)

</div>

## Project Overview

Student Marks Predictor is an end-to-end machine learning application that solves two related academic analytics problems:

- Regression: predict a student's final exam score from academic, behavioral, and demographic inputs.
- Classification: predict whether the student is likely to pass or fail.

The project is structured as a portfolio-ready ML system, not a single notebook. It includes data ingestion, cleaning, EDA, feature engineering, model comparison, hyperparameter tuning, model persistence, and an interactive Streamlit application.

## Features

- UCI Student Performance dataset integration with a deterministic offline fallback dataset.
- Data quality handling for missing values, duplicates, invalid values, categorical encoding, and scaling.
- Training inputs use values recorded in the UCI dataset; the app no longer asks for invented attendance, sleep, assignment, participation, or income estimates.
- Regression models: Linear Regression, Decision Tree, Random Forest, Gradient Boosting, and optional XGBoost.
- Classification models: Logistic Regression, Decision Tree, Random Forest, SVM, Gradient Boosting, and optional XGBoost.
- Hyperparameter tuning with `RandomizedSearchCV`.
- Saved `joblib` artifacts for regression, classification, preprocessing, encoder, and scaler.
- Streamlit interface with score prediction and a calibrated pass probability.
- Reproducible notebooks for EDA and model training.

## Screenshots

Add screenshots after running the Streamlit app:

- `screenshots/app_home.png`
- `screenshots/prediction_result.png`
- `reports/figures/regression_feature_importance.png`
- `reports/figures/classification_feature_importance.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/roc_curve.png`

## Dataset

Primary source: [UCI Machine Learning Repository, Student Performance](https://archive.ics.uci.edu/dataset/320/student%2Bperformance), by Paulo Cortez. The repository includes the original Math (`student-mat.csv`, 395 records) and Portuguese (`student-por.csv`, 649 records) data files under `data/raw/`. The loader uses the Math course file by default, so training works offline. Both files are available under CC BY 4.0; credit the UCI dataset and Cortez when reusing them.

The training code attempts to download:

```text
https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip
```

The records describe students at two Portuguese schools. The Math dataset has 395 students. Final grade (`G3`, 0–20) is scaled to 0–100. The app trains on directly recorded fields: gender, age, weekly study-time category, absences, mother and father education levels, school and family support, paid classes, internet access, past failures, and grades for the first two periods. Pass/fail uses a configurable project threshold of 8/20 (40/100); change `PASS_THRESHOLD` in `src/constants.py` if the school uses another rule.

The app does not show classroom participation or attendance percentage because the source does not measure them. It uses the recorded absence count instead. The loader fails with a clear message if real UCI data cannot be found or downloaded; it will not silently train on synthetic data.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Project Structure

```text
student-marks-predictor/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── EDA.ipynb
│   └── Model_Training.ipynb
├── models/
│   ├── regression.pkl
│   ├── classifier.pkl
│   ├── preprocessor.pkl
│   ├── encoders_scaler.pkl
│   └── metrics.json
├── reports/
│   └── figures/
├── screenshots/
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── predict.py
│   └── utils.py
├── app.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── LICENSE
└── .gitignore
```

## Machine Learning Workflow

1. Load the bundled UCI Math data or download it if absent.
2. Keep directly observed predictors and scale the target grade to 0–100.
3. Remove duplicates and correct invalid numeric ranges.
4. Split data into training and held-out test sets.
5. Compare candidate models and tune Random Forest models with cross-validation on the training split.
6. Evaluate selected models once on the held-out test split.
7. Save models, preprocessing artifacts, metrics, and diagnostic plots.
8. Serve predictions through Streamlit.

## Exploratory Data Analysis

The EDA notebook includes:

- Missing-value audit
- Duplicate-record check
- Summary statistics
- IQR outlier detection
- Histograms
- Box plots
- Final-score distribution
- Pass/fail distribution
- Correlation heatmap
- Pair plot
- Categorical distributions
- Feature importance preview

Each graph is followed by an interpretation explaining what the visualization contributes to model design.

## Algorithms Used

Regression:

- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor
- Gradient Boosting Regressor
- XGBoost Regressor, when installed

Classification:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Machine
- Gradient Boosting Classifier
- XGBoost Classifier, when installed

## Evaluation Metrics

Regression:

- MAE
- MSE
- RMSE
- R2 Score

Classification:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC Curve
- Confusion Matrix

## Run Training

```bash
python -m src.train
```

Generated artifacts:

- `models/regression.pkl`
- `models/classifier.pkl`
- `models/preprocessor.pkl`
- `models/encoders_scaler.pkl`
- `models/metrics.json`
- `reports/figures/regression_model_comparison.csv`
- `reports/figures/classification_model_comparison.csv`
- `reports/figures/regression_feature_importance.png`
- `reports/figures/classification_feature_importance.png`
- `reports/figures/confusion_matrix.png`
- `reports/figures/roc_curve.png`

## Run the Web App

```bash
streamlit run app.py
```

The app sidebar accepts source-recorded student and term details and returns:

- Predicted final score
- Pass/fail result
- Estimated probability of passing (calibrated on training folds)

## Results

The values below are generated by the latest training run. They come from one held-out test split; cross-validation on the training data is used for model selection.

Selected regression model: Tuned Random Forest Regressor

| Metric | Value |
| --- | ---: |
| MAE | 5.3014 |
| MSE | 65.8260 |
| RMSE | 8.1133 |
| R2 | 0.8689 |

Selected classification model: Random Forest Classifier recalibrated at 40/100 using previous parameters

| Metric | Value |
| --- | ---: |
| Accuracy | 0.9114 |
| Precision | 0.9143 |
| Recall | 0.9846 |
| F1 Score | 0.9481 |

The final metrics are saved to `models/metrics.json`, and comparison tables are saved under `reports/figures/`.

The source records term grades, absences, study-time category, past failures, family education/support, and course support variables. The latest held-out evaluation is saved to `models/metrics.json`.

## Future Improvements

- Add model monitoring for prediction drift.
- Add SHAP explanations for richer local interpretability.
- Add a REST API with FastAPI.
- Add automated CI checks for formatting and training smoke tests.
- Expand the dataset with school-specific and semester-specific records.
- Add threshold optimization for pass/fail decisions.

## License

This project is licensed under the MIT License. See `LICENSE` for details.

## Author

Aditya Verma

Portfolio project for GitHub, LinkedIn, and internship applications.
