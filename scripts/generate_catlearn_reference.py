"""Generate reference data from DTU catlearn for approval testing.

Run via: pixi run -e python python scripts/generate_catlearn_reference.py
"""

import sys

sys.path.insert(0, __import__("os").environ.get("CATLEARN_PATH", "dtu_catlearn"))

import json
import numpy as np
from catlearn.regression.gp.models.gp import GaussianProcess
from catlearn.regression.gp.models.tp import TProcess
from catlearn.regression.gp.kernel.se import SE


def make_data():
    """Harmonic potential E = 0.5*(r-2)^2 for 2-atom system."""
    X, Y = [], []
    for d in [1.5, 1.7, 1.9, 2.0, 2.1, 2.3, 2.5]:
        X.append([0, 0, 0, d, 0, 0])
        Y.append([0.5 * (d - 2.0) ** 2])
    return np.array(X), np.array(Y)


def run_model(model_cls, X, Y, label):
    kernel = SE(use_derivatives=False)
    hp = {"length": np.array([1.0]), "noise": np.array([-5.0])}
    model = model_cls(kernel=kernel, hp=hp)
    model.train(X, Y)

    test_dists = [1.6, 1.8, 2.0, 2.2, 2.4]
    X_test = np.array([[0, 0, 0, d, 0, 0] for d in test_dists])
    pred_tuple = model.predict(X_test)
    var_tuple = model.predict_variance(X_test)

    pred = pred_tuple[0] if isinstance(pred_tuple, tuple) else pred_tuple
    var = var_tuple[0] if isinstance(var_tuple, tuple) else var_tuple

    result = {
        "model": label,
        "train_X": X.tolist(),
        "train_Y": Y.tolist(),
        "test_X": X_test.tolist(),
        "predictions": pred.tolist(),
        "variances": var.tolist(),
        "hyperparameters": {
            k: v.tolist() if isinstance(v, np.ndarray) else float(v)
            for k, v in model.hp.items()
        },
    }

    if hasattr(model, "get_hyperprior_parameters"):
        a, b = model.get_hyperprior_parameters()
        result["hyperprior_a"] = float(a)
        result["hyperprior_b"] = float(b)

    return result


if __name__ == "__main__":
    X, Y = make_data()

    for cls, label, fname in [
        (GaussianProcess, "GP", "tests/reference/catlearn_gp_reference.json"),
        (TProcess, "TP", "tests/reference/catlearn_tp_reference.json"),
    ]:
        try:
            ref = run_model(cls, X, Y, label)
            with open(fname, "w") as f:
                json.dump(ref, f, indent=2)
            preds = np.array(ref["predictions"]).flatten()
            print(f"{label}: {len(preds)} predictions saved to {fname}")
            print(f"  preds: {preds}")
            print(f"  hp: {ref['hyperparameters']}")
        except Exception as e:
            print(f"{label} failed: {e}")
            import traceback

            traceback.print_exc()
