import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.inspection import PartialDependenceDisplay
import warnings

# Suppress annoying macOS Accelerate BLAS warnings and SHAP warnings
warnings.filterwarnings('ignore', category=RuntimeWarning)
warnings.filterwarnings('ignore', category=UserWarning)

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from evaluate import load_and_split_data

def plot_feature_importances(models_dir: str, X_train: pd.DataFrame, output_dir: str):
    """Plots and saves global feature importances for tree-based models."""
    print("Generating global feature importances...")
    
    # Load tree-based models
    model_names = ['random_forest', 'gradient_boosting', 'xgboost']
    
    for name in model_names:
        model_path = os.path.join(models_dir, f"{name}.joblib")
        if not os.path.exists(model_path):
            print(f"  Model {name} not found at {model_path}, skipping.")
            continue
            
        model = joblib.load(model_path)
        
        # Get feature importances
        if name == 'xgboost':
            importances = model.feature_importances_
        else:
            importances = model.feature_importances_
            
        feat_imp = pd.Series(importances, index=X_train.columns).sort_values(ascending=False)
        
        plt.figure(figsize=(10, 6))
        sns.barplot(x=feat_imp.values, y=feat_imp.index, palette='viridis')
        plt.title(f"Global Feature Importance - {name.replace('_', ' ').title()}")
        plt.xlabel("Importance Score")
        plt.ylabel("Features")
        plt.tight_layout()
        
        plot_path = os.path.join(output_dir, f"feature_importance_{name}.png")
        plt.savefig(plot_path)
        plt.close()
        print(f"  Saved importance plot to {plot_path}")

def run_shap_analysis(best_model, X_train: pd.DataFrame, X_test: pd.DataFrame, y_test: pd.Series, output_dir: str):
    """Performs SHAP analysis and saves summary, dependence, and waterfall plots."""
    print("Performing SHAP Analysis...")
    
    # We will use TreeExplainer for the tree-based model
    explainer = shap.TreeExplainer(best_model)
    
    # SHAP values can be computed on a subset of test data for performance
    # 500 samples represents the test set distribution well
    np.random.seed(42)
    sample_indices = np.random.choice(X_test.index, size=min(500, len(X_test)), replace=False)
    X_test_subset = X_test.loc[sample_indices]
    y_test_subset = y_test.loc[sample_indices]
    
    # Calculate SHAP values
    print("  Calculating SHAP values...")
    # explainer(X) returns a shap.Explanation object which contains values, base_values, and data
    shap_explanation = explainer(X_test_subset)
    
    # In binary classification, some explainers return shap values for both classes (shape: [N, D, 2])
    # Let's inspect the shap values and convert if necessary
    shap_values = shap_explanation.values
    
    # For RandomForestClassifier from sklearn, TreeExplainer returns a list of arrays or a 3D array
    # depending on the SHAP version. Let's make it robust:
    if isinstance(shap_explanation.values, list):
        # List of arrays (one per class). We want class 1 (churn).
        shap_explanation_churn = shap.Explanation(
            values=shap_explanation.values[1],
            base_values=shap_explanation.base_values[1],
            data=shap_explanation.data,
            feature_names=shap_explanation.feature_names
        )
    elif len(shap_explanation.values.shape) == 3:
        # Shape: [N, D, 2] -> Select index 1 (churn)
        shap_explanation_churn = shap.Explanation(
            values=shap_explanation.values[:, :, 1],
            base_values=shap_explanation.base_values[:, 1],
            data=shap_explanation.data,
            feature_names=shap_explanation.feature_names
        )
    else:
        shap_explanation_churn = shap_explanation
        
    # 1. Global SHAP Summary Plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_explanation_churn, X_test_subset, show=False)
    plt.title("SHAP Global Feature Impact (Class 1 - Churn)", fontsize=14, pad=20)
    plt.tight_layout()
    summary_path = os.path.join(output_dir, "shap_summary_plot.png")
    plt.savefig(summary_path)
    plt.close()
    print(f"  Saved SHAP summary plot to {summary_path}")
    
    # Find top 4 features based on mean absolute SHAP value
    mean_abs_shap = np.abs(shap_explanation_churn.values).mean(axis=0)
    top_feature_indices = np.argsort(mean_abs_shap)[::-1][:4]
    top_features = [X_train.columns[idx] for idx in top_feature_indices]
    print(f"  Top 4 features by SHAP value: {top_features}")
    
    # 2. SHAP Dependence Plots for Top Features
    for feature in top_features:
        plt.figure(figsize=(8, 5))
        # shap.dependence_plot expects values directly or explainer
        shap.dependence_plot(feature, shap_explanation_churn.values, X_test_subset, show=False)
        plt.title(f"SHAP Dependence Plot - {feature}", fontsize=12, pad=15)
        plt.tight_layout()
        dep_path = os.path.join(output_dir, f"shap_dependence_{feature.lower()}.png")
        plt.savefig(dep_path)
        plt.close()
        print(f"  Saved SHAP dependence plot for {feature} to {dep_path}")
        
    # 3. Individual SHAP Waterfall Plots
    # Predict probabilities for our subset to identify high-risk vs low-risk customers
    # Handle both sklearn and xgboost models
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(X_test_subset)[:, 1]
    else:
        probs = best_model.predict(X_test_subset)
        
    df_subset_results = pd.DataFrame({
        'original_idx': sample_indices,
        'probability': probs,
        'actual': y_test_subset.values
    })
    
    # Find one high-risk customer (prob > 0.7) and one low-risk (prob < 0.15)
    high_risk_candidates = df_subset_results[df_subset_results['probability'] > 0.70]
    low_risk_candidates = df_subset_results[df_subset_results['probability'] < 0.15]
    
    # Fallback to max/min if no candidates match threshold
    high_risk_idx_local = high_risk_candidates.index[0] if not high_risk_candidates.empty else df_subset_results['probability'].idxmax()
    low_risk_idx_local = low_risk_candidates.index[0] if not low_risk_candidates.empty else df_subset_results['probability'].idxmin()
    
    # Generate waterfall plots
    for label, idx_local in [('high_risk', high_risk_idx_local), ('low_risk', low_risk_idx_local)]:
        customer_prob = df_subset_results.loc[idx_local, 'probability']
        customer_actual = df_subset_results.loc[idx_local, 'actual']
        
        plt.figure(figsize=(10, 6))
        # shap.plots.waterfall takes a single slice of Explanation object
        shap.plots.waterfall(shap_explanation_churn[idx_local], show=False)
        plt.title(f"Customer Explainability ({label.replace('_', ' ').title()})\nPredicted Churn Prob: {customer_prob:.2f} (Actual: {'Churned' if customer_actual == 1 else 'Retained'})", fontsize=12, pad=15)
        plt.tight_layout()
        waterfall_path = os.path.join(output_dir, f"shap_waterfall_{label}.png")
        plt.savefig(waterfall_path)
        plt.close()
        print(f"  Saved SHAP waterfall plot ({label}) to {waterfall_path}")

def run_partial_dependence(best_model, X_train: pd.DataFrame, output_dir: str):
    """Generates Partial Dependence Plots for the top numeric features."""
    print("Generating Partial Dependence Plots (PDP)...")
    
    # Choose top continuous numeric features
    features_to_plot = ['Age', 'Balance', 'NumOfProducts']
    
    fig, ax = plt.subplots(figsize=(15, 5))
    PartialDependenceDisplay.from_estimator(
        best_model, 
        X_train, 
        features=features_to_plot, 
        ax=ax,
        grid_resolution=50
    )
    plt.suptitle("Partial Dependence Plots (PDP) for Top Features", fontsize=14, y=1.02)
    plt.tight_layout()
    
    pdp_path = os.path.join(output_dir, "pdp_plots.png")
    plt.savefig(pdp_path)
    plt.close()
    print(f"  Saved PDP plot to {pdp_path}")

def main():
    processed_path = "churn_prediction/data/processed_features.csv"
    models_dir = "churn_prediction/outputs/models"
    plots_dir = "churn_prediction/outputs/plots"
    
    os.makedirs(plots_dir, exist_ok=True)
    
    # 1. Load Data
    X_train, X_test, y_train, y_test = load_and_split_data(processed_path)
    
    # 2. Plot Global Feature Importances for all tree models
    plot_feature_importances(models_dir, X_train, plots_dir)
    
    # 3. Load the best model (Random Forest based on evaluate.py results)
    best_model_path = os.path.join(models_dir, "random_forest.joblib")
    if not os.path.exists(best_model_path):
        print(f"ERROR: Best model not found at {best_model_path}")
        sys.exit(1)
        
    best_model = joblib.load(best_model_path)
    print(f"\nLoaded best model from {best_model_path}")
    
    # 4. Run SHAP analysis on the best model
    run_shap_analysis(best_model, X_train, X_test, y_test, plots_dir)
    
    # 5. Run PDP
    run_partial_dependence(best_model, X_train, plots_dir)
    
    print("\n" + "=" * 60)
    print("PHASE 3 COMPLETE: Explainability analysis and plots generated successfully.")
    print("=" * 60)

if __name__ == "__main__":
    main()
