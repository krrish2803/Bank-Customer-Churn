import pandas as pd
import numpy as np
import os
import sys
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, roc_curve, confusion_matrix
)

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models import get_models

def load_and_split_data(processed_csv_path: str, target_col: str = 'Exited', test_size: float = 0.2, random_state: int = 42):
    """Loads preprocessed features, splits into train/test, scales continuous numerical features."""
    if not os.path.exists(processed_csv_path):
        raise FileNotFoundError(f"Processed dataset not found at {processed_csv_path}")
        
    df = pd.read_csv(processed_csv_path)
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Stratified Split (80/20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Scale Numerical Features (fit on train only, apply to test)
    num_cols = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'EstimatedSalary',
        'Balance_to_Salary_Ratio', 'Product_Density', 'Engagement_Product_Interaction', 
        'Age_Tenure_Interaction'
    ]
    
    # We will copy to avoid warnings
    X_train = X_train.copy()
    X_test = X_test.copy()
    
    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])
    
    # Save the scaler for use in the streamlit app
    os.makedirs('churn_prediction/outputs/models', exist_ok=True)
    scaler_path = 'churn_prediction/outputs/models/scaler.joblib'
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    return X_train, X_test, y_train, y_test

def evaluate_thresholds(y_true, y_probs, thresholds=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
    """Computes Precision and Recall at multiple decision thresholds."""
    records = []
    for th in thresholds:
        preds = (y_probs >= th).astype(int)
        acc = accuracy_score(y_true, preds)
        prec = precision_score(y_true, preds, zero_division=0)
        rec = recall_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        records.append({
            'Threshold': th,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
    return pd.DataFrame(records)

def run_evaluation_pipeline(processed_csv_path: str):
    """Trains all models, computes metrics, plots comparisons, and saves results."""
    print("=" * 60)
    print("PHASE 2: Model Development & Evaluation")
    print("=" * 60)
    
    # 1. Load and Split Data
    X_train, X_test, y_train, y_test = load_and_split_data(processed_csv_path)
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    
    # Initialize models
    models = get_models()
    
    # Data structures for results
    metrics_list = []
    model_predictions = {}
    model_probabilities = {}
    
    # Setup plots
    os.makedirs('churn_prediction/outputs/plots', exist_ok=True)
    
    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)
        
        # Save model
        model_path = f"churn_prediction/outputs/models/{name.lower()}.joblib"
        joblib.dump(model, model_path)
        print(f"  Model saved to {model_path}")
        
        # Predict
        preds = model.predict(X_test)
        # Class probabilities (column 1 for class 1)
        probs = model.predict_proba(X_test)[:, 1]
        
        model_predictions[name] = preds
        model_probabilities[name] = probs
        
        # Metrics
        acc = accuracy_score(y_test, preds)
        prec = precision_score(y_test, preds)
        rec = recall_score(y_test, preds)
        f1 = f1_score(y_test, preds)
        auc = roc_auc_score(y_test, probs)
        
        metrics_list.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1,
            'ROC-AUC': auc
        })
        
        print(f"  Accuracy : {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f} | ROC-AUC: {auc:.4f}")
        
        # 1. Confusion Matrix
        cm = confusion_matrix(y_test, preds)
        plt.figure(figsize=(5, 4))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                    xticklabels=['Retained', 'Exited'], 
                    yticklabels=['Retained', 'Exited'])
        plt.title(f'Confusion Matrix - {name}')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.tight_layout()
        plt.savefig(f"churn_prediction/outputs/plots/confusion_matrix_{name.lower()}.png")
        plt.close()
        
        # 2. Add to cumulative ROC plot
        fpr, tpr, _ = roc_curve(y_test, probs)
        plt.figure(1) # active cumulative ROC figure
        plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})")
        
    # Finalize and save Cumulative ROC curve
    plt.figure(1)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Guessing (AUC = 0.50)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('ROC Curves Comparison')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("churn_prediction/outputs/plots/roc_comparison.png")
    plt.close()
    
    # Create Comparison Table
    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.sort_values(by='ROC-AUC', ascending=False, inplace=True)
    
    # Save metrics table
    df_metrics.to_csv("churn_prediction/outputs/model_comparison.csv", index=False)
    
    os.makedirs('churn_prediction/reports', exist_ok=True)
    with open("churn_prediction/reports/model_comparison.md", "w") as f:
        f.write("# Model Comparison Results\n\n")
        f.write(df_metrics.to_markdown(index=False))
        f.write("\n")
        
    print("\n" + "=" * 60)
    print("MODEL COMPARISON TABLE:")
    print(df_metrics.to_string(index=False))
    print("=" * 60)
    
    # 3. Threshold analysis for the best performing model (highest ROC-AUC)
    best_model_name = df_metrics.iloc[0]['Model']
    print(f"\nPerforming Threshold Analysis for Best Model: {best_model_name}")
    best_probs = model_probabilities[best_model_name]
    
    df_th = evaluate_thresholds(y_test, best_probs)
    df_th.to_csv("churn_prediction/outputs/threshold_analysis.csv", index=False)
    print("\nThreshold Performance:")
    print(df_th.to_string(index=False))
    print("=" * 60)
    
    # Return best model name and split data for next steps
    return best_model_name, X_train, X_test, y_train, y_test

if __name__ == "__main__":
    processed_path = "churn_prediction/data/processed_features.csv"
    run_evaluation_pipeline(processed_path)
