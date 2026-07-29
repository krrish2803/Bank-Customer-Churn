import pandas as pd
import numpy as np
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Add src to python path if not present
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from features import engineer_features

def check_missing_values(df: pd.DataFrame) -> pd.Series:
    """Computes the percentage of missing values per column."""
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    return missing_percent

def verify_target(df: pd.DataFrame, target_col: str = 'Exited') -> bool:
    """Verifies that the target column is fully populated and contains only 0 and 1."""
    if target_col not in df.columns:
        print(f"ERROR: Target column '{target_col}' not found in dataset.", file=sys.stderr)
        return False
    
    col_data = df[target_col]
    if col_data.isnull().any():
        print(f"ERROR: Target column '{target_col}' contains missing values.", file=sys.stderr)
        return False
        
    unique_vals = set(col_data.unique())
    if not unique_vals.issubset({0, 1}):
        print(f"ERROR: Target column '{target_col}' contains non-binary values: {unique_vals}", file=sys.stderr)
        return False
        
    return True

def drop_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drops non-informative columns: CustomerId, Surname, and constant Year."""
    cols_to_drop = []
    
    # CustomerId and Surname are non-informative
    for col in ['CustomerId', 'Surname']:
        if col in df.columns:
            cols_to_drop.append(col)
            
    # Check if Year is constant across all rows
    if 'Year' in df.columns:
        if df['Year'].nunique() == 1:
            cols_to_drop.append('Year')
            print(f"Info: Dropping 'Year' because it is constant ({df['Year'].iloc[0]}) across all rows.")
        else:
            print(f"Info: Keeping 'Year' as it has multiple unique values: {df['Year'].unique()}")
            
    return df.drop(columns=cols_to_drop)

def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encodes categorical variables Geography and Gender.
    Uses drop_first=True to avoid dummy variable trap.
    """
    df = df.copy()
    
    # Standard one-hot encoding for Geography and Gender
    # If Geography has France, Germany, Spain -> drop_first=True yields Geography_Germany, Geography_Spain (France is baseline)
    # If Gender has Female, Male -> drop_first=True yields Gender_Male (Female is baseline)
    # We will cast dummy columns to int (0/1) for clean representation
    df = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True, dtype=int)
    
    return df

def get_class_balance(df: pd.DataFrame, target_col: str = 'Exited') -> tuple:
    """Returns the class distribution of the target variable."""
    counts = df[target_col].value_counts()
    percentages = df[target_col].value_counts(normalize=True) * 100
    return counts, percentages

def run_preprocessing_pipeline(filepath: str, output_dir: str = 'churn_prediction/data') -> pd.DataFrame:
    """Runs the full Phase 1 preprocessing pipeline."""
    print("=" * 60)
    print("PHASE 1: Data Preprocessing & Feature Engineering")
    print("=" * 60)
    
    # 1. Load CSV
    print(f"Loading raw data from: {filepath} ...")
    if not os.path.exists(filepath):
        print(f"ERROR: Raw data file not found at {filepath}", file=sys.stderr)
        sys.exit(1)
    df = pd.read_csv(filepath)
    print(f"Successfully loaded dataset with shape: {df.shape}")
    
    # 2. Check for missing values
    print("\n--- Missing Values Analysis ---")
    missing_pct = check_missing_values(df)
    for col, pct in missing_pct.items():
        print(f"  {col:16s}: {pct:.2f}% missing")
    
    # 3. Verify target
    print("\n--- Target Integrity Check ---")
    if not verify_target(df, 'Exited'):
        print("CRITICAL ERROR: Target check failed. Terminating pipeline.", file=sys.stderr)
        sys.exit(1)
    print("  Target column 'Exited' is clean and fully binary (0/1).")
    
    # 4. Drop non-informative columns
    print("\n--- Column Pruning ---")
    df_pruned = drop_columns(df)
    print(f"  Shape after dropping non-informative columns: {df_pruned.shape}")
    
    # 5. Feature Engineering
    print("\n--- Feature Engineering ---")
    df_engineered = engineer_features(df_pruned)
    print(f"  Engineered features added. Shape: {df_engineered.shape}")
    print(f"  New columns: {list(df_engineered.columns[-4:])}")
    
    # 6. Encode categorical variables
    print("\n--- Categorical Variable Encoding ---")
    df_encoded = encode_categorical(df_engineered)
    print(f"  Shape after encoding Geography & Gender: {df_encoded.shape}")
    print(f"  Columns: {list(df_encoded.columns)}")
    
    # 7. Check class balance
    print("\n--- Class Balance Report ---")
    counts, percentages = get_class_balance(df_encoded, 'Exited')
    for val in [0, 1]:
        label = "Retained (0)" if val == 0 else "Churned (1)"
        print(f"  {label:12s}: {counts[val]:5d} rows ({percentages[val]:.2f}%)")
        
    is_imbalanced = percentages[0] < 30 or percentages[1] < 30
    if is_imbalanced:
        print("  WARNING: Class distribution is imbalanced (<30% in one class).")
        print("  This requires appropriate metrics (F1, ROC-AUC, Precision, Recall) in evaluation.")
    else:
        print("  Class distribution is balanced (both classes >=30%).")
        
    # 8. Output clean dataset
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'processed_features.csv')
    df_encoded.to_csv(output_path, index=False)
    print(f"\nClean preprocessed dataset saved to: {output_path}")
    print("=" * 60)
    
    return df_encoded

if __name__ == "__main__":
    # If run as a script, execute on the default file
    # We can pass the path as argument
    raw_path = "../European_Bank.csv" if os.path.exists("../European_Bank.csv") else "European_Bank.csv"
    run_preprocessing_pipeline(raw_path)
