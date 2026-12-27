"""Classifier factory. Uses XGBoost with the paper's settings when installed,
otherwise sklearn HistGradientBoosting (same family, so results are comparable in spirit)."""
from sklearn.calibration import CalibratedClassifierCV
from sklearn.utils.class_weight import compute_sample_weight

try:
    from xgboost import XGBClassifier
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


def base_model(seed=0):
    if HAVE_XGB:
        return XGBClassifier(max_depth=3, n_estimators=100, learning_rate=1, random_state=seed, n_jobs=-1)
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_depth=3, max_iter=60, learning_rate=0.2, random_state=seed)


def fit_model(X, y, calibrate=False, method="isotonic", seed=0):
    w = compute_sample_weight("balanced", y)           # inverse-frequency class weights
    m = base_model(seed)
    if calibrate:
        m = CalibratedClassifierCV(m, method=method, cv=3)
    return m.fit(X, y, sample_weight=w)
