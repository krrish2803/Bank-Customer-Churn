# Predictive Churn Intelligence System for Retail Banking
**Author**: Retail Banking Analytics & Data Science Team  
**Domain**: Retail Banking (Unified Mentor Finance Analytics)  
**Audience**: Executive Committee & Retail Banking Stakeholders  

---

## Abstract
This paper presents the development and deployment of the **Predictive Churn Intelligence System**, an explainable machine learning framework designed to predict customer churn and optimize customer retention for our retail banking operations. Utilizing demographic and transactional data from 10,000 active customer accounts, we analyze a base churn rate of **20.37%**. We evaluate five classifier architectures: Logistic Regression, Decision Trees, Random Forests, Gradient Boosting, and XGBoost. The Random Forest model achieved the highest overall predictive performance with a Receiver Operating Characteristic Area Under the Curve (ROC-AUC) of **0.8640**. To address class imbalance and the high financial cost of undetected customer exits, we recommend shifting the production decision threshold from the default **0.50** to **0.30**. This shift increases the churn detection rate (Recall) from **44.23%** to **62.16%**, maximizing our F1-Score to **61.19%**. Explainability is incorporated using SHAP (SHapley Additive exPlanations) values to provide model transparency, establish operational trust, and ensure compliance with retail banking standards.

---

## 1. Background
In retail banking, customer retention is a primary driver of long-term profitability. Acquiring a new customer is estimated to be five to seven times more expensive than retaining an existing client. Despite having access to rich, multi-dimensional customer data (including balances, product holdings, demographics, and activity indicators), our retail banking division has historically lacked a proactive, explainable churn prediction capability. This has resulted in reactive, broad-brushed, and costly marketing retention campaigns that are initiated only after a customer has started the process of closing their account.

The primary objective of the **Predictive Churn Intelligence System** is to establish a proactive retention framework. This system:
1.  Predicts client churn risk with high accuracy.
2.  Generates individual customer risk scores to empower branch staff.
3.  Identifies key behavior and product drivers behind customer decisions.

The secondary objectives are to:
*   Minimize false negatives (unflagged clients who subsequently exit).
*   Provide robust model interpretability (SHAP values) to build trust with branch managers and relationship managers.
*   Enable interactive "What-If" scenario simulations to evaluate the return on investment of targeted retention campaigns before committing marketing budgets.

---

## 2. Exploratory Data Analysis

### 2.1 Data Overview & Class Balance
The source dataset contains records for 10,000 customers across three European regions, featuring 12 predictor columns and the binary target variable `Exited` (where 1 indicates the customer has churned and 0 indicates they have been retained).
*   **Retained (Class 0)**: 7,963 customers (**79.63%**)
*   **Churned (Class 1)**: 2,037 customers (**20.37%**)

This base rate shows a significant class imbalance (~20% churn). In this context, evaluating predictive models using raw accuracy is highly misleading. A dummy majority-class classifier that naively predicts every customer will stay would achieve a **79.63% accuracy** rate. However, its Precision, Recall, and F1-Score on the churn class would be **0.00%**, rendering it useless for proactive customer retention. Therefore, our evaluation prioritizes **F1-Score** and **ROC-AUC** as the primary metrics of model success.

### 2.2 Key EDA Findings

*   **Age-Based Churn Risk**: Risk increases dramatically during middle age. The churn rate among customers aged **50–60** is **56.21%** (representing our highest-risk demographic segment), compared to only **7.52%** for customers under 30 and **12.09%** for those aged 30–40.
*   **Geographic Risk Variance**: Customer churn is highly regional. The churn rate in our **German** branch is **32.44%**—roughly double the rate of **France** (**16.15%**) and **Spain** (**16.67%**).
*   **Gender Discrepancy**: Female customers exhibit a significantly higher churn rate (**25.07%**) than male customers (**16.46%**).
*   **The Product Sweet Spot**: A non-linear relationship exists between the number of products a customer holds and their churn behavior. Customers holding exactly **2 products** exhibit the lowest churn rate (**7.58%**). Conversely, churn rises to **27.71%** for single-product customers, and spikes to **82.71%** for 3-product customers and **100.00%** for 4-product customers.
*   **Linear Correlation with Target**: The Pearson correlation coefficients of numerical variables with `Exited` confirm that `Age` (+0.2853) and `Balance` (+0.1185) have the strongest positive linear relationships with churn, while active member status (`IsActiveMember`, -0.1561) is the strongest protective indicator.

### 2.3 Preprocessing & Feature Engineering Summary
To prepare the dataset for machine learning, the following pipeline was implemented:

| Feature/Operation | Action Taken | Business Rationale |
| :--- | :--- | :--- |
| **CustomerId, Surname** | Dropped | Non-informative unique identifiers that lead to overfitting. |
| **Year** | Dropped | Constant column value (2025) across all rows, offering no predictive variance. |
| **Geography, Gender** | One-Hot Encoded | Converted categorical values to binary dummy variables (`Geography_Germany`, `Geography_Spain`, `Gender_Male`) for model compatibility. |
| **Numerical Features** | Scaled | Standardized continuous variables (`CreditScore`, `Age`, `Tenure`, `Balance`, `NumOfProducts`, `EstimatedSalary`) using `StandardScaler` to ensure stable optimization. |
| **Balance-to-Salary Ratio** | Engineered | Defined as $\frac{\text{Balance}}{\text{EstimatedSalary} + 1}$. Captures customer asset depth relative to estimated income. |
| **Product Density** | Engineered | Defined as $\frac{\text{NumOfProducts}}{\text{Tenure} + 1}$. Measures the intensity of bank product adoption relative to customer tenure. |
| **Engagement-Product Interaction** | Engineered | Defined as $\text{IsActiveMember} \times \text{NumOfProducts}$. Captures the interaction between account activity level and product holding. |
| **Age-Tenure Interaction** | Engineered | Defined as $\text{Age} \times \text{Tenure}$. Represents the duration of customer loyalty scaled by their age. |

---

## 3. Methodology
Our implementation framework uses an 80/20 stratified train-test split, ensuring the 20.37% churn distribution is preserved across both sets. 

We trained and cross-evaluated five distinct model architectures:
1.  **Logistic Regression**: Serving as our baseline linear model, trained with L2 regularization.
2.  **Decision Tree Classifier**: Configured with a maximum depth of 6 to prevent overfitting.
3.  **Random Forest Classifier**: An ensemble bagging model utilizing 150 decision trees with a max depth of 10.
4.  **Gradient Boosting Classifier**: An ensemble boosting model with 150 estimators and a learning rate of 0.08.
5.  **XGBoost Classifier**: An optimized gradient boosting framework utilizing 150 estimators, a learning rate of 0.08, and a max depth of 5.

### Evaluation Priority
Given the class imbalance, **ROC-AUC** is prioritized as the primary model discriminator because it evaluates the model's ability to rank risk probabilities independently of a single decision threshold. **Recall** is prioritized over raw accuracy because a false negative (failing to identify a customer who subsequently leaves) results in a lost relationship and lost deposit volume, which is far costlier than a false positive (initiating an outreach campaign or offering fee waivers to a loyal customer).

### Explainability Focus
We integrated SHAP value calculations (SHAP TreeExplainer), global feature importances, and Partial Dependence Plots (PDP) directly into the system. This interpretability layer is critical for two reasons:
1.  **Regulatory Compliance**: Internal bank risk models must explain *why* specific clients are flagged as high risk.
2.  **Business Trust**: Branch managers and relationship managers will only adopt model recommendations if the model's drivers align with banking intuition.

---

## 4. Results

### 4.1 Model Comparison
The trained models were evaluated on the test set (2,000 customers). The comparative metrics are detailed below:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.8680** | **0.8295** | **0.4423** | **0.5769** | **0.8640** |
| **Gradient Boosting** | 0.8645 | 0.7576 | 0.4914 | 0.5961 | 0.8616 |
| **XGBoost** | 0.8680 | 0.7761 | 0.4939 | 0.6036 | 0.8601 |
| **Decision Tree** | 0.8595 | 0.7788 | 0.4324 | 0.5561 | 0.8386 |
| **Logistic Regression** | 0.8070 | 0.5778 | 0.1916 | 0.2878 | 0.7736 |

The **Random Forest** model achieved the highest performance with an ROC-AUC of **0.8640**, narrowly outperforming the runner-up model (**Gradient Boosting**, ROC-AUC of **0.8616**) and the third-place model (**XGBoost**, ROC-AUC of **0.8601**). Consequently, the Random Forest classifier has been selected as the active model for our production pipeline.

### 4.2 Threshold Optimization
To maximize retention campaign effectiveness, we optimized the decision threshold. The table below compares the performance of the production Random Forest model at different thresholds:

| Threshold | Accuracy | Precision | Recall | F1-Score | Churners Caught (per 100) | Unnecessary Offers (per 100 flagged) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.50 (Default)** | 0.8680 | 82.95% | 44.23% | 57.69% | ~44 | ~17 |
| **0.30 (Recommended)** | 0.8395 | 60.24% | 62.16% | 61.19% | ~62 | ~40 |

#### Business Impact & Decision
We declare **0.30 as the Recommended Production Threshold** for the system:
*   At the default **0.50** threshold, the bank misses **55.77%** of churning customers (Recall = 44.23%).
*   At our optimized threshold of **0.30**, we increase our churn detection rate to **62.16%** (+18% improvement), and maximize the F1-Score to **61.19%**.
*   *Cost-Benefit Analysis*: For every 100 customers flagged under the 0.30 threshold, roughly 60 will be actual churners (Precision = 60.24%) and 40 will be false alarms. The cost of sending retention marketing offers (e.g. fee waivers, lower loan rates) to 40 stable customers is far outweighed by the interest income saved from retaining the 18 additional high-value customers who would have otherwise exited undetected.

### 4.3 SHAP-Based Driver Analysis
We conducted SHAP analysis on the Random Forest model to verify feature impact directions:

1.  **IsActiveMember (Activity Index)**:
    *   *Behavioral Driver*: Active membership (`IsActiveMember = 1`) contributes a negative SHAP value (protective factor), whereas inactivity (`IsActiveMember = 0`) contributes a positive SHAP value, driving the risk score up. This aligns with retail banking behavior where digital/card usage indicates account integration.
2.  **NumOfProducts (U-Shaped Risk Profile)**:
    *   *Behavioral Driver*: Holding exactly 2 products contributes a strong negative SHAP value, reducing churn risk. Holding 1 product, or 3+ products, contributes a strong positive SHAP value, increasing risk.
    *   *Strategic Insight*: This disproves the naive "more products = more loyal" assumption. Customers with 3 or 4 products are experiencing high friction, forced cross-selling, or billing errors, making them extremely prone to exiting.
3.  **Geography_Germany (Regional Risk)**:
    *   *Behavioral Driver*: German residency contributes a positive SHAP value, increasing churn risk.
    *   *Proxy vs. Causal Analysis*: We must treat this geographic indicator as a proxy rather than a causal driver. Preliminary checks indicate that our German customer base exhibits a higher average balance and age skew. This positive SHAP correlation is likely driven by localized competitor pricing and regional wealth management offerings rather than an independent geographic effect. This is flagged for further statistical isolation.
4.  **Age 40–60 (Demographic Risk)**:
    *   *Behavioral Driver*: Customers aged 40–60 show a sharp positive shift in SHAP values. This represents the peak asset accumulation phase, where customers are highly sensitive to fee structures and wealth management alternatives, leading to active account consolidation.

---

## 5. Key Insights

1.  **The Multi-Product Sweet Spot (Actionable Finding)**:
    Product holdings exhibit a strict U-shaped risk curve. Customers with **2 products** are highly loyal (churn rate of **7.58%**). Single-product customers show high churn (**27.71%**), and multi-product customers (3 or 4 products) show extreme churn (**82.71%** and **100.00%**). Increasing product holding *only* prevents churn if it transitions a customer from 1 product to 2. Over-selling beyond 2 products triggers extreme attrition.
2.  **German Division Risk Exposure**:
    Our German retail division has an overall customer churn rate of **32.44%**, double that of France (**16.15%**) and Spain (**16.67%**).
3.  **Middle-Age Retention Risk**:
    Customers in the **50–60** age bracket exhibit a **56.21%** churn rate, and those aged **40–50** exhibit a **33.97%** churn rate. This is our highest-priority demographic for wealth advisory and relationship manager intervention.
4.  **Active Engagement is Protective**:
    Active membership (`IsActiveMember`) has a Pearson correlation of **-0.1561** with churn. Re-engaging inactive accounts is our most direct operational lever to prevent exits.

---

## 6. Limitations

*   **Undetected Churners**: Even at our optimized 0.30 threshold, our system misses **37.84%** of churning clients (Recall = 62.16%). This represent a continuing deposit risk that requires supplementary heuristics or lower thresholds for ultra-high-net-worth accounts.
*   **Geographic Confounding**: The German division's higher churn rate is correlated with higher age and balance profiles. We cannot claim a causal "country effect" without executing a propensity score matching analysis to control for these confounding variables.
*   **Cross-Sectional Constraints**: Our dataset represents a single point-in-time snapshot. It lacks longitudinal transaction histories (e.g. month-over-month decline in card transactions or deposit withdrawals), which are critical for catching churn early in the process.
*   **Class Imbalance Limitations**: The 20.37% minority base rate limits the baseline predictive capability. Resolving this without sacrificing precision will require advanced sampling methods (such as SMOTE) or custom loss-function adjustments in future iterations.

---

## 7. Recommendations

1.  **Production Deployment at 0.30 Decision Rule**:
    Deploy the Random Forest model using the optimized **0.30 threshold** as the production classification rule. Branch software should flag customers exceeding this risk score for immediate relationship manager outreach.
2.  **Deploy a Cross-Selling Threshold Limit**:
    Establish checking and savings account bundles to move single-product customers (27.71% churn) to the 2-product sweet spot (7.58% churn). Implement an operational policy restricting aggressive product cross-selling beyond 2 products unless specifically initiated by the customer, to prevent fee fatigue.
3.  **Implement Digital Re-Activation Campaigns**:
    Given that active membership is a key protective factor, the bank should launch digital re-activation campaigns (e.g. mobile app promotions, active-use credit card rewards) targeting inactive customers.
4.  **Establish Wealth Preservation Desk for Middle-Aged Clients**:
    Launch a specialized wealth preservation desk targeting clients aged 40–60 with high account balances. Provide low-fee wealth advisory services to combat assets leaving to competitor institutions.
5.  **Conduct a Product Audit in Germany**:
    Initiate an immediate compliance and product suitability audit in our German branch network. This audit must determine if localized fees, digital platform performance, or competitor products are driving the elevated 32.44% German churn rate.

---

## 8. Conclusion
The **Predictive Churn Intelligence System** transitions our bank's customer retention strategy from reactive exit management to proactive risk mitigation. By moving beyond simple demographic segmentation and incorporating engineered behavioral interaction metrics, our system achieves an ROC-AUC of **0.8640**. Shifting the operational decision rule to a **0.30 threshold** allows our retail branch network to catch **62.16%** of potential exits. Combined with SHAP-based local explainability, front-line banking staff are provided with the transparency needed to execute high-impact customer retention campaigns.
