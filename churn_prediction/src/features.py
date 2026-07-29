import pandas as pd

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineers derived features for the customer churn dataset.
    
    Features engineered:
    1. Balance_to_Salary_Ratio: Balance / (EstimatedSalary + 1)
    2. Product_Density: NumOfProducts / (Tenure + 1)
    3. Engagement_Product_Interaction: IsActiveMember * NumOfProducts
    4. Age_Tenure_Interaction: Age * Tenure
    """
    # Create a copy to prevent SettingWithCopyWarning
    df = df.copy()
    
    # 1. Balance-to-Salary ratio (avoiding division by zero with +1)
    df['Balance_to_Salary_Ratio'] = df['Balance'] / (df['EstimatedSalary'] + 1)
    
    # 2. Product density (NumOfProducts relative to Tenure)
    df['Product_Density'] = df['NumOfProducts'] / (df['Tenure'] + 1)
    
    # 3. Engagement-product interaction
    df['Engagement_Product_Interaction'] = df['IsActiveMember'] * df['NumOfProducts']
    
    # 4. Age-tenure interaction
    df['Age_Tenure_Interaction'] = df['Age'] * df['Tenure']
    
    return df
