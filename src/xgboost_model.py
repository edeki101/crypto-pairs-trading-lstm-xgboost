"""XGBoost trading-action classifier."""
from xgboost import XGBClassifier


def build_classifier(random_state=42):
    """Return an untrained classifier; tune only within chronological training data."""
    return XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=random_state,
    )


def encode_actions(actions):
    """Map short/flat/long labels to 0/1/2."""
    mapping = {"short": 0, "flat": 1, "long": 2}
    unknown = set(actions) - set(mapping)
    if unknown:
        raise ValueError(f"Unknown action labels: {unknown}")
    return actions.map(mapping), mapping
