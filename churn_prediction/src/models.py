from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb

def get_models(random_state: int = 42):
    """
    Returns a dictionary of models to be trained and evaluated.
    Includes baseline (Logistic Regression) and advanced ensemble methods.
    """
    models = {
        'Logistic_Regression': LogisticRegression(
            max_iter=1000, 
            random_state=random_state, 
            solver='lbfgs'
        ),
        'Decision_Tree': DecisionTreeClassifier(
            max_depth=6, 
            random_state=random_state
        ),
        'Random_Forest': RandomForestClassifier(
            n_estimators=150, 
            max_depth=10, 
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1
        ),
        'Gradient_Boosting': GradientBoostingClassifier(
            n_estimators=150, 
            learning_rate=0.08, 
            max_depth=5, 
            random_state=random_state
        ),
        'XGBoost': xgb.XGBClassifier(
            n_estimators=150, 
            learning_rate=0.08, 
            max_depth=5, 
            random_state=random_state,
            use_label_encoder=False,
            eval_metric='logloss',
            n_jobs=-1
        )
    }
    return models
