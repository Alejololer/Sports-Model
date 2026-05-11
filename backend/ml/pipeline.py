import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, brier_score_loss

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "xgb_ligapro.json")

class WalkForwardValidator:
    """
    Implements a strict Walk-Forward Validation strategy specifically for time-series sports data
    to avoid future-leakage and account for meta shifts throughout seasons.
    """
    def __init__(self, n_splits=5, initial_train_size=100):
        self.n_splits = n_splits
        self.initial_train_size = initial_train_size

    def validate(self, X: pd.DataFrame, y: pd.Series, sample_weight: pd.Series | None = None):
        if len(X) < self.initial_train_size * 2:
            raise ValueError("Insufficient data for walk-forward validation")

        results = []
        
        # Sort by date implicitly assumed here if index is chronological
        step_size = (len(X) - self.initial_train_size) // self.n_splits
        
        for i in range(self.n_splits):
            train_end = self.initial_train_size + (i * step_size)
            test_end = train_end + step_size if i < self.n_splits - 1 else len(X)
            
            X_train = X.iloc[:train_end]
            y_train = y.iloc[:train_end]
            X_test = X.iloc[train_end:test_end]
            y_test = y.iloc[train_end:test_end]
            train_weights = None if sample_weight is None else sample_weight.iloc[:train_end]
            
            model = xgb.XGBClassifier(
                n_estimators=100, 
                learning_rate=0.05, 
                max_depth=4, # Keep shallow to prevent overfitting noisy prop data
                eval_metric='logloss'
            )
            
            model.fit(X_train, y_train, sample_weight=train_weights)
            preds = model.predict(X_test)
            probs = model.predict_proba(X_test)[:, 1]
            
            acc = accuracy_score(y_test, preds)
            brier = brier_score_loss(y_test, probs)
            
            results.append({
                'split': i+1,
                'accuracy': acc,
                'brier_score': brier,
                'train_size': len(X_train),
                'test_size': len(X_test)
            })
            
        return pd.DataFrame(results)

def calculate_kelly_criterion(probability: float, decimal_odds: float, fraction: float = 0.5) -> float:
    """
    Calculates the fractional Kelly Criterion for a wager to determine the suggested stake size.
    probability: Model's predicted true probability (0.0 to 1.0)
    decimal_odds: Bookmaker's decimal odds (e.g., 1.90)
    fraction: Kelly multiplier to reduce variance (often 0.25 to 0.5)
    Returns percentage of bankroll to bet (0.0 to 100.0)
    """
    if decimal_odds <= 1.0:
        return 0.0
        
    b = decimal_odds - 1.0
    q = 1.0 - probability
    p = probability
    
    # Kelly Formula: f* = (bp - q) / b
    f_star = (b * p - q) / b
    
    if f_star <= 0:
        return 0.0 # No edge, no bet
        
    # Apply fractional kelly
    wager_percentage = (f_star * fraction) * 100
    
    return wager_percentage

def train_and_save(retrain=False):
    """
    Train XGBoost on all finished matches and save to MODEL_PATH.
    Returns (model, validation_results_df | None, training_size).
    Raises ValueError if not enough data.
    """
    from ml.features import build_training_matrix, FEATURE_COLS

    if not retrain and os.path.exists(MODEL_PATH):
        model = xgb.XGBClassifier()
        model.load_model(MODEL_PATH)
        print(f"Loaded existing model from {MODEL_PATH}")
        return model, None, 0

    df = build_training_matrix()
    if df.empty:
        raise ValueError("No finished match data available for training.")

    X = df[FEATURE_COLS]
    y = df['target']
    sample_weight = df['sample_weight'] if 'sample_weight' in df.columns else None

    val_results = None
    if len(df) >= 200:
        validator = WalkForwardValidator()
        try:
            val_results = validator.validate(X, y, sample_weight=sample_weight)
            print("Walk-forward validation results:")
            print(val_results.to_string())
        except ValueError as e:
            print(f"Walk-forward skipped: {e}")

    model = xgb.XGBClassifier(
        n_estimators=200,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric='logloss',
        random_state=42,
    )
    model.fit(X, y, sample_weight=sample_weight)
    print(f"Model trained on {len(df)} finished matches.")

    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    model.save_model(MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")

    return model, val_results, len(df)


def run_pipeline(retrain=False):
    """
    Predict upcoming fixtures using the saved model (train first if no model on disk).
    Pass retrain=True to force a fresh training run before predicting.
    Returns list of dicts with prediction results.
    """
    from ml.features import build_prediction_rows, FEATURE_COLS

    model, _, _ = train_and_save(retrain=retrain)

    upcoming = build_prediction_rows()
    if not upcoming:
        return []

    predictions = []
    for match, feat_dict in upcoming:
        X_pred = pd.DataFrame([feat_dict])[FEATURE_COLS]
        prob = float(model.predict_proba(X_pred)[0][1])

        implied_prob = feat_dict['implied_prob_home']
        decimal_odds = 1.0 / implied_prob if implied_prob > 0 else 2.0
        edge = prob - implied_prob
        kelly = calculate_kelly_criterion(prob, decimal_odds, fraction=0.25)

        predictions.append({
            'match': match,
            'predicted_probability': prob,
            'bookmaker_odds': decimal_odds,
            'model_edge': edge,
            'kelly_criterion_stake': kelly,
        })

    return predictions


if __name__ == "__main__":
    print("Testing ML calculations:")
    stake = calculate_kelly_criterion(probability=0.55, decimal_odds=2.10, fraction=0.25)
    print(f"Edge found! Suggesting stake: {stake:.2f}% of bankroll")
