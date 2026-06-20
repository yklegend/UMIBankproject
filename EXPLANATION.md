
# EXPLANATION.md: Predicting Customer Subscription

## 1. Problem Statement

The goal of this project was to build and evaluate a machine learning model to predict which customers are likely to subscribe to a term deposit. This is a binary classification problem where the target variable 'y' indicates whether a customer subscribed ('yes') or not ('no'). Key aspects included focused Exploratory Data Analysis (EDA), training and comparing two models (Logistic Regression and a chosen main model), proper evaluation using multiple metrics, and interpreting model insights.

## 2. Exploratory Data Analysis (EDA)

### Data Loading and Initial Inspection

The dataset `bank-full.csv` was loaded using pandas. The separator was identified as ';'.

### Class Distribution of Target Variable 'y'

We observed a significant class imbalance in the target variable 'y':
- 'no': 39922 (88.30%)
- 'yes': 5289 (11.70%)

This imbalance was noted as crucial, and strategies like `class_weight='balanced'` were later applied to the models to mitigate its effect on training.

### Feature Identification

- **Categorical Features**: 'job', 'marital', 'education', 'default', 'housing', 'loan', 'contact', 'month', 'poutcome'
- **Numerical Features**: 'age', 'balance', 'day', 'duration', 'campaign', 'pdays', 'previous'

### Missing Values

No missing values were found in any of the columns, simplifying the preprocessing step.

### Target Variable Encoding

The target variable 'y' was encoded into numerical format:
- 'no': 0
- 'yes': 1

## 3. Data Preprocessing

### One-Hot Encoding

All identified categorical features (excluding the target 'y') were one-hot encoded using `pd.get_dummies`. This converted categorical variables into a numerical format suitable for machine learning models, resulting in an expanded feature set.

### Data Splitting

The dataset was split into training and testing sets using `train_test_split` with a 80/20 ratio. `stratify=y` was used to maintain the same class distribution in both training and test sets, which is particularly important given the observed class imbalance.

- `X_train` shape: (36168, 42)
- `X_test` shape: (9043, 42)
- `y_train` and `y_test` maintained the ~88% 'no' and ~12% 'yes' distribution.

## 4. Model Training and Evaluation

Two models were trained and compared:
1.  **Baseline**: Logistic Regression
2.  **Main Model**: Random Forest Classifier

Both models were initialized with `random_state=42` for reproducibility and `class_weight='balanced'` to address the class imbalance. The models were evaluated based on Accuracy, Precision, Recall, and F1-Score, along with a detailed classification report.

### Logistic Regression Performance (Baseline)

- **Accuracy**: 0.8456
- **Precision**: 0.4181
- **Recall**: 0.8157
- **F1 Score**: 0.5529

**Classification Report:**
```
              precision    recall  f1-score   support

           0       0.97      0.85      0.91      7985
           1       0.42      0.82      0.55      1058

    accuracy                           0.85      9043
   macro avg       0.70      0.83      0.73      9043
weighted avg       0.91      0.85      0.87      9043
```
Logistic Regression showed good recall for the positive class (82%), indicating it successfully identified a high proportion of actual subscribers. However, its precision was relatively low (42%), meaning many of its 'yes' predictions were incorrect.

### Random Forest Performance (Main Model)

- **Accuracy**: 0.9041
- **Precision**: 0.6914
- **Recall**: 0.3261
- **F1 Score**: 0.4432

**Classification Report:**
```
              precision    recall  f1-score   support

           0       0.92      0.98      0.95      7985
           1       0.69      0.33      0.44      1058

    accuracy                           0.90      9043
   macro avg       0.80      0.65      0.70      9043
weighted avg       0.89      0.90      0.89      9043
```

Random Forest achieved higher accuracy and significantly better precision (69%) for the positive class compared to Logistic Regression. However, its recall for the positive class (33%) was much lower, meaning it missed a larger number of actual subscribers. The F1-score for the positive class was also lower than Logistic Regression.

### Model Comparison

- **Logistic Regression**: Better at identifying actual subscribers (higher recall) but with more false positives (lower precision).
- **Random Forest**: Better at ensuring its 'yes' predictions are correct (higher precision) but misses more actual subscribers (lower recall).

The choice between these models depends on the business objective. If minimizing false negatives (missing potential subscribers) is critical, Logistic Regression might be preferred. If minimizing false positives (incorrectly targeting non-subscribers) is more important, Random Forest performs better.

## 5. Interpretation of Individual Predictions (Random Forest Model)

We selected sample customers from the test set to illustrate model predictions:

**Sample Customers Predicted 'Yes' (Subscribed):**
- These customers had a `predicted_y` of 1 and typically high `probability_y` scores, aligning with features often associated with term deposit subscriptions (e.g., positive balance, recent contact, or 'success' from previous campaigns).

**Sample Customers Predicted 'No' (Not Subscribed):**
- These customers had a `predicted_y` of 0 and generally low `probability_y` scores, often correlating with features like high 'campaign' values, negative 'pdays' (no prior contact), or 'unknown' poutcome.

## 6. Saved Models

The trained models have been saved as:
- `logistic_regression_model.pkl`
- `random_forest_model.pkl`

These files can be loaded for future use, such as making new predictions or deploying the models.

## 7. Conclusion

This project successfully built and evaluated two machine learning models for predicting customer subscription. The EDA highlighted class imbalance, which was addressed during model training. While Logistic Regression achieved higher recall for the positive class, Random Forest offered better precision and overall accuracy. The choice of the 'best' model depends on the specific business priorities regarding false positives vs. false negatives. Both models provide valuable insights into customer behavior related to term deposit subscriptions.
