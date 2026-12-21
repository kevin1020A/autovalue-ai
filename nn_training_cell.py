# ============================================================================
# STEP: Deep Learning - Neural Network Ensemble ("Deep Ensembles")
# Paste this as ONE new cell in the notebook, AFTER the final model was saved
# (it uses X_train, X_valid, X_test, y_train, y_valid, y_test,
#  numeric_features, categorical_features, RANDOM_STATE from the notebook).
# It creates:  used_car_nn_ensemble.joblib   (upload it next to app.py on GitHub)
# ============================================================================
import time
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

N_NETS = 5                     # how many neural networks in the ensemble
HIDDEN = (256, 128, 64)        # 3 hidden layers
MAX_ROWS = 150_000             # speed limit for training (set None to use everything)

X_fit = pd.concat([X_train, X_valid])
y_fit = pd.concat([y_train, y_valid])
if MAX_ROWS and len(X_fit) > MAX_ROWS:
    keep = X_fit.sample(MAX_ROWS, random_state=RANDOM_STATE).index
    X_fit, y_fit = X_fit.loc[keep], y_fit.loc[keep]


def make_network(seed):
    pre = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                          ("scaler", StandardScaler())]), numeric_features),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("encoder", OneHotEncoder(handle_unknown="ignore", min_frequency=20))]),
         categorical_features),
    ])
    mlp = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", alpha=1e-3,
                       learning_rate_init=1e-3, early_stopping=True, validation_fraction=0.1,
                       n_iter_no_change=10, max_iter=200, random_state=seed)
    # the network learns log(price): more stable, prices are always positive
    return TransformedTargetRegressor(regressor=Pipeline([("preprocessor", pre), ("model", mlp)]),
                                      func=np.log1p, inverse_func=np.expm1)


nn_models = []
for i in range(N_NETS):
    t0 = time.time()
    boot = X_fit.sample(frac=1.0, replace=True, random_state=RANDOM_STATE + i)  # each net sees a different resample
    net = make_network(seed=RANDOM_STATE + i).fit(boot, y_fit.loc[boot.index])
    nn_models.append(net)
    print(f"Network {i + 1}/{N_NETS} trained in {time.time() - t0:.0f}s")

# ---- evaluate on the untouched test set
all_preds = np.vstack([m.predict(X_test) for m in nn_models])
mean_pred, std_pred = all_preds.mean(axis=0), all_preds.std(axis=0, ddof=1)
nn_mae = mean_absolute_error(y_test, mean_pred)
nn_r2 = r2_score(y_test, mean_pred)
coverage = float(np.mean(np.abs(y_test.values - mean_pred) <= 2 * std_pred))  # how often the +-2 std range holds the real price

print(f"\nNeural ensemble  ->  Test MAE: {nn_mae:,.0f} | Test R2: {nn_r2:.4f}")
print(f"The +-2 std range contained the real price for {coverage:.0%} of test cars")

nn_bundle = {
    "models": nn_models, "n_nets": N_NETS, "hidden": HIDDEN,
    "test_mae": float(nn_mae), "test_r2": float(nn_r2), "coverage": coverage,
    "sklearn_version": sklearn.__version__,
}
joblib.dump(nn_bundle, "used_car_nn_ensemble.joblib")
try:
    joblib.dump(nn_bundle, "/content/drive/MyDrive/used_car_nn_ensemble.joblib")
except Exception:
    pass
print("Saved: used_car_nn_ensemble.joblib")
