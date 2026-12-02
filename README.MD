# Customer Churn Prediction

A Machine Learning project to predict customer churn using Logistic Regression. This project analyzes customer characteristics, identifies potential churn risks, and provides a simple interactive prediction application built with Streamlit.

## Project Overview

Customer churn occurs when customers stop using a company's products or services. Identifying customers who are likely to churn can help businesses develop better customer retention strategies.

The objective of this project is to build a classification model that predicts whether a customer is likely to leave a telecommunications service.

## Objectives

- Analyze customer characteristics and churn patterns.
- Identify factors associated with customer churn.
- Build a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Optimize the classification threshold based on validation data.
- Deploy the model through an interactive Streamlit application.

## Dataset

The project uses a Telco Customer Churn dataset containing customer demographics, subscribed services, contract information, payment methods, and billing details.

The dataset features used in this project include:

| Category | Features |
|---|---|
| Customer Information | Gender, SeniorCitizen, Partner, Dependents |
| Account Information | Tenure, Contract, PaperlessBilling, PaymentMethod |
| Phone Services | PhoneService, MultipleLines |
| Internet Services | InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport |
| Additional Services | StreamingTV, StreamingMovies |
| Billing Information | MonthlyCharges, TotalCharges |

**Target variable:** `Churn`

- `Yes`: Customer churned.
- `No`: Customer did not churn.

A total of 19 features were used for model training. Customer ID was excluded because it does not provide meaningful predictive information.

## Project Workflow

1. **Data Preparation**
   - Inspect dataset structure and data types.
   - Handle missing values.
   - Separate features and target variable.

2. **Exploratory Data Analysis (EDA)**
   - Analyze customer churn distribution.
   - Explore relationships between customer characteristics and churn.
   - Identify high-risk customer segments.

3. **Data Preprocessing**
   - Median imputation for numerical features.
   - Most-frequent imputation for categorical features.
   - StandardScaler for numerical features.
   - OneHotEncoder for categorical features.

4. **Model Development**
   - Train a Logistic Regression classifier.
   - Use stratified data splitting.
   - Evaluate the model on validation and test data.

5. **Threshold Optimization**
   - Adjust the classification threshold using validation data.
   - Select a threshold that provides a better balance between precision and recall.

6. **Deployment**
   - Combine preprocessing and classification into a Scikit-learn Pipeline.
   - Save the trained pipeline and classification threshold using Joblib.
   - Build an interactive application using Streamlit.

## Model Performance

**Model:** Logistic Regression

**Selected classification threshold:** 0.6275

Test evaluation results:

| Metric | Score |
|---|---:|
| Accuracy | 76.93% |
| Precision | 55.29% |
| Recall | 68.45% |
| F1-Score | 61.17% |

### Confusion Matrix

| | Predicted No Churn | Predicted Churn |
|---|---:|---:|
| Actual No Churn | 828 | 207 |
| Actual Churn | 118 | 256 |

### Performance Interpretation

- **Accuracy (76.93%)**: The model correctly classified approximately 76.93% of test observations.
- **Precision (55.29%)**: Of all customers predicted to churn, approximately 55.29% actually churned.
- **Recall (68.45%)**: The model identified approximately 68.45% of all actual churn customers.
- **F1-Score (61.17%)**: The harmonic mean of precision and recall.

The model prioritizes identifying potential churn customers while maintaining a balance between false positives and false negatives.

**Evaluation note:** The test dataset was previously used during exploratory threshold experiments. Therefore, these test results should be considered indicative rather than a fully independent final performance estimate. A new untouched test set is recommended for rigorous final evaluation.

## Key Business Insights

Exploratory Data Analysis revealed several patterns associated with customer churn:

### 1. Contract Type

| Contract | Churn Rate |
|---|---:|
| Month-to-month | 42.71% |
| One year | 11.27% |
| Two year | 2.83% |

Customers with month-to-month contracts showed substantially higher churn rates than customers with longer contracts.

### 2. Internet Service

| Internet Service | Churn Rate |
|---|---:|
| DSL | 18.96% |
| Fiber optic | 41.89% |
| No internet service | 7.40% |

Customers using Fiber optic services had the highest observed churn rate among the internet service categories.

### 3. High-Risk Customer Segment

The combination of Fiber optic and month-to-month contracts showed a churn rate of **54.61%**.

This segment represents an important target for further customer retention analysis.

### Business Recommendations

- Prioritize retention campaigns for customers with month-to-month contracts.
- Investigate customer satisfaction and service quality among Fiber optic subscribers.
- Evaluate targeted offers for customers with multiple churn risk indicators.
- Use model predictions as decision-support information rather than automatic cancellation-risk decisions.

These findings describe associations in the dataset and should not be interpreted as proof of causal relationships.

## Streamlit Application

The trained model is deployed through an interactive Streamlit application.

Application features:

- Customer information input.
- Feature descriptions through hover tooltips.
- Churn probability prediction.
- Configurable classification threshold stored with the model.
- Prediction result and basic retention recommendation.

## Project Structure

customer-churn-prediction/
│
├── app.py
├── cust-churn.ipynb
├── requirements.txt
├── README.md
├── .gitignore
│
└── models/
    ├── model_churn.pkl
    └── threshold_churn.pkl
```


## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

## Limitations

- The model is trained on historical customer data and may not generalize to other telecommunications companies.
- The classification threshold reflects a trade-off between precision and recall.
- Test metrics are not fully independent because the test data was previously involved in exploratory threshold experiments.
- Predictions indicate statistical risk, not certainty that a customer will churn.

## Future Improvements

- Evaluate the model using a completely untouched test dataset.
- Improve precision and recall through further validation-based experimentation.
- Add model monitoring and prediction logging.
- Expand the application with customer risk segmentation and retention analytics.

---

Dataset: Telco Customer Churn

Source: Kaggle

The dataset is used for educational and machine learning portfolio purposes.

**Project Focus:** Machine Learning, Classification, Customer Analytics, and Model Deployment.
