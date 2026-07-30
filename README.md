Telco Customer Churn Analysis
Project Overview
This project builds two machine learning models on the IBM Telco Customer Churn dataset to support a telecom retention team:
Regression Model — Predicts a customer's MonthlyCharges based on their service plan and demographics
Classification Model — Predicts whether a customer will Churn (Yes/No) based on their profile and services
Unlike copy-paste implementations, this workflow follows the full data science pipeline: data cleaning → exploratory data analysis → feature engineering → model training → evaluation → business interpretation.
Dataset
Source: IBM Telco Customer Churn Dataset
Size: 7,043 customers × 21 columns
Targets:
MonthlyCharges (continuous) — regression target
Churn (Yes/No) — classification target
Key Columns
Table
Column	Type	Description
customerID	ID	Unique identifier (dropped for modeling)
gender	Binary	Male / Female
SeniorCitizen	Numeric	0 = No, 1 = Yes
Partner	Binary	Has partner: Yes / No
Dependents	Binary	Has dependents: Yes / No
tenure	Numeric	Months as a customer (0–72)
PhoneService	Binary	Has phone service
MultipleLines	Categorical	Yes / No / No phone service
InternetService	Categorical	DSL / Fiber optic / No
OnlineSecurity	Categorical	Yes / No / No internet service
OnlineBackup	Categorical	Yes / No / No internet service
DeviceProtection	Categorical	Yes / No / No internet service
TechSupport	Categorical	Yes / No / No internet service
StreamingTV	Categorical	Yes / No / No internet service
StreamingMovies	Categorical	Yes / No / No internet service
Contract	Categorical	Month-to-month / One year / Two year
PaperlessBilling	Binary	Yes / No
PaymentMethod	Categorical	Electronic check / Mailed check / Bank transfer / Credit card
MonthlyCharges	Numeric	Target for regression ($18.25–$118.75)
TotalCharges	Numeric	Total amount charged (text → cleaned to numeric)
Churn	Binary	Target for classification: Yes / No
Workflow
1. Data Cleaning
TotalCharges conversion: The column was stored as text (object dtype) and converted to numeric using pd.to_numeric(errors='coerce')
Missing values: 11 customers with tenure = 0 had blank TotalCharges. These were imputed with 0 (new customers who had not yet been billed)
2. Exploratory Data Analysis (EDA)
EDA was performed to understand distributions, identify weak features, and detect data leakage before modeling.
Key EDA Findings
Table
Finding	Impact on Modeling
TotalCharges ≈ tenure × MonthlyCharges (correlation = 0.9996)	Leakage identified — TotalCharges dropped from regression model
TotalCharges and tenure correlated at 0.83 in classification features	Multicollinearity — TotalCharges dropped from classification model too
gender, PhoneService, MultipleLines showed flat churn rates (~25%)	Weak predictors — dropped from classification model
Churn is imbalanced: 73.5% No / 26.5% Yes	Use class_weight='balanced' and stratified train-test split
tenure shows bimodal distribution (spikes at 0 and 70–72 months)	Strong signal: new customers are high-risk
InternetService_Fiber optic churn rate = ~40% vs DSL = ~20%	Major business insight for retention team
Contract_Month-to-month churn rate = ~42% vs Two year = ~3%	The #1 driver of churn
PaymentMethod_Electronic check churn rate = ~45%	Hidden red flag identified
3. Feature Engineering & Preprocessing
Feature Selection
Table
Model	Dropped Columns	Reason
Regression	customerID, gender, TotalCharges, Churn	ID is useless; gender has no pricing signal; TotalCharges is leakage; Churn is the other target
Classification	customerID, gender, PhoneService, MultipleLines, TotalCharges, MonthlyCharges	Weak signals removed; TotalCharges causes multicollinearity; MonthlyCharges is the other target
Encoding
One-Hot Encoding (pd.get_dummies(drop_first=True)) applied to all categorical features
drop_first=True avoids the dummy variable trap (multicollinearity among encoded columns)
Train-Test Split
Test size: 20%
Random state: 42 (for reproducibility)
Classification: stratify=y used to preserve the 73.5%/26.5% churn ratio in both train and test sets
Feature Scaling
StandardScaler applied to both models
Fit only on training data, then transform both train and test (prevents data leakage from test set into training)
4. Model Training
Model 1: Linear Regression (MonthlyCharges Prediction)
Python
from sklearn.linear_model import LinearRegression

reg_model = LinearRegression()
reg_model.fit(X_reg_train_scaled, y_reg_train)
Why Linear Regression? The task asks for a linear model, and MonthlyCharges is a continuous target. Linear Regression learns the pricing formula directly from service features.
Model 2: Logistic Regression (Churn Prediction)
Python
from sklearn.linear_model import LogisticRegression

clf_model = LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000)
clf_model.fit(X_clf_train_scaled, y_clf_train)
Why Logistic Regression? Despite the name, Logistic Regression is a classification algorithm. It outputs probabilities (0–1) and is highly interpretable — perfect for explaining churn drivers to business stakeholders. class_weight='balanced' handles the 26.5% churn imbalance by penalizing missed churners more heavily.
Results
Regression Model: Predicting MonthlyCharges
Table
Metric	Value	Interpretation
MSE	1.11	Mean squared error
RMSE	$1.05	Predictions are off by ~$1 on average
R²	0.9988	Model explains 99.88% of price variance
Note: The near-perfect R² is expected because MonthlyCharges in this dataset is essentially a deterministic price catalog (base plan + add-ons). The model learned the pricing formula.
Top Pricing Drivers
Table
Feature	Coefficient	Business Meaning
InternetService_Fiber optic	+$12.38	Premium internet tier
StreamingTV_Yes	+$4.86	Add-on service
StreamingMovies_Yes	+$4.85	Add-on service
PhoneService_Yes	+$2.98	Base phone line
MultipleLines_Yes	+$2.48	Extra phone lines
OnlineSecurity_Yes	+$2.28	Security add-on
TechSupport_Yes	+$2.28	Support add-on
Classification Model: Predicting Churn
Table
Metric	Value	Interpretation
Accuracy	74.95%	Overall correct predictions
Precision	~51%	When model flags churn, it's right half the time
Recall	78%	Catches 4 out of 5 customers who actually churn
F1 Score	~0.62	Balance between precision and recall
Why accuracy alone is misleading: A "dumb" model that always predicts "No churn" would score 73.46% accuracy. Our model is only ~1.5% better in accuracy, but its recall of 78% means it actually catches at-risk customers — the metric that matters for retention.
Confusion Matrix
plain
                 Predicted
              Stay    Churn
Actual Stay    743     292
       Churn    75      299
Table
Outcome	Count	Meaning
True Negatives (Stay/Stay)	743	Correctly identified loyal customers
True Positives (Churn/Churn)	299	✅ Caught at-risk customers
False Positives (Stay/Churn)	292	Loyal customers flagged (wasted offers)
False Negatives (Churn/Stay)	75	❌ Missed churners
Top Churn Drivers (Feature Coefficients)
Table
Feature	Coefficient	EDA Validation
InternetService_Fiber optic	+0.42	✅ Fiber churns at ~40% (highest)
PaymentMethod_Electronic check	+0.19	✅ E-check churns at ~45%
PaperlessBilling_Yes	+0.17	✅ Correlates with month-to-month contracts
StreamingMovies_Yes	+0.16	✅ Slight churn increase
StreamingTV_Yes	+0.15	✅ Slight churn increase
SeniorCitizen	+0.06	✅ Seniors churn more
Top Retention Protectors
Table
Feature	Coefficient	EDA Validation
tenure	-0.70	✅ Longer tenure = lower churn
Contract_Two year	-0.62	✅ Two-year churn: ~3%
Contract_One year	-0.31	✅ One-year churn: ~11%
OnlineSecurity_Yes	-0.18	✅ Security reduces churn
TechSupport_Yes	-0.15	✅ Support reduces churn
Dependents_Yes	-0.11	✅ Families stay longer
Business Insights for the Retention Team
Immediate Actions
Convert month-to-month customers to annual contracts
Month-to-month churn: 42%
One-year churn: 11%
Two-year churn: 3%
Even a small discount for signing a 1-year contract would dramatically reduce churn
Investigate Fiber Optic customers
Fiber churns at 2× the rate of DSL (40% vs 20%)
Possible causes: higher price sensitivity, service quality issues, or competitor poaching
Switch electronic check customers to auto-pay
E-check churn: ~45% vs ~15–19% for other payment methods
Auto-pay (bank transfer or credit card) creates stickiness and reduces friction
Target new customers (tenure < 12 months)
800+ customers at month 0 — highest risk group
Proactive check-ins at months 3, 6, and 9
Bundle security and tech support with fiber plans
Customers without these add-ons churn at ~40%
Bundling could reduce fiber churn while increasing revenue
Pricing Insights
The regression model acts as a pricing calculator: given a customer's services, it can predict their expected monthly bill within ~$1
Useful for: spotting billing errors, validating negotiation requests, and auditing plan configurations
Key Learnings
Table
Concept	Application in This Project
Data Leakage	TotalCharges was derived from tenure × MonthlyCharges — had to be dropped from regression
Multicollinearity	TotalCharges and tenure were 83% correlated — keeping both made classification coefficients unstable and untrustworthy
Class Imbalance	73.5% No churn vs 26.5% Yes — accuracy is misleading; recall and F1 matter more
EDA → Decisions	Charts directly drove feature dropping, imputation strategy, and model expectations
Interpretability	Logistic Regression coefficients tell a clear business story that Random Forests or Neural Networks cannot
Scaling	Essential for Linear/Logistic Regression so features with larger ranges don't dominate
Requirements
plain
pandas
numpy
scikit-learn
matplotlib
seaborn
How to Run
Load the dataset from the IBM GitHub URL
Run data cleaning cells (convert TotalCharges, handle NaNs)
Run EDA cells (distributions, churn rate by category, correlations)
Run preprocessing cells (feature selection, encoding, train-test split, scaling)
Run model training cells (Linear Regression + Logistic Regression)
Run evaluation cells (metrics + coefficient interpretation)


ZAWYAR RASHID
Built as a step-by-step learning project covering the full ML workflow: cleaning → EDA → preprocessing → modeling → evaluation → business interpretation.
