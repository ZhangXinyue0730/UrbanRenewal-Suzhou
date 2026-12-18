"""Dependency check only. Synthetic values have no research interpretation."""
import torch
import numpy as np
import xgboost as xgb
import shap

x = np.arange(40, dtype=np.float32).reshape(20, 2)
y = np.arange(20) >= 10
model = xgb.XGBClassifier(n_estimators=3, n_jobs=1).fit(x, y)
d = xgb.DMatrix(x)
booster = model.get_booster()
contributions = booster.predict(d, pred_contribs=True)
np.testing.assert_allclose(contributions.sum(axis=1), booster.predict(d, output_margin=True), atol=1e-5)
print("Booster contributions OK", torch.__version__, xgb.__version__, shap.__version__)
