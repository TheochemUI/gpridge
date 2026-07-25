"""Generate catlearn GP/TP reference data using the CuH2 test configurations.

Uses the same training data as SCGTest.cpp for approval testing.
Run via: pixi run -e python python scripts/generate_catlearn_cuh2_reference.py
"""

import sys

sys.path.insert(0, __import__("os").environ.get("CATLEARN_PATH", "dtu_catlearn"))

import json
import numpy as np
from catlearn.regression.gp.models.gp import GaussianProcess
from catlearn.regression.gp.models.tp import TProcess
from catlearn.regression.gp.kernel.se import SE

# CuH2 test data from SCGTest.cpp
x = np.array(
    [
        [
            8.982373164830571,
            9.937230835772036,
            7.894416323850492,
            7.652483227274959,
            9.955905494573976,
            7.877879589983660,
        ],
        [
            8.978562773030582,
            9.932116280672286,
            7.898827614144257,
            7.648887496635559,
            9.955170515128863,
            7.872742150466696,
        ],
    ]
)

# Energies from the y vector
Y = np.array([[-3.65643013685606], [-3.63814555606453]])

# Test points: training data + perturbed
x_test = np.vstack([x, x + 0.01 * np.random.RandomState(42).randn(*x.shape)])

for model_cls, label in [(GaussianProcess, "GP"), (TProcess, "TP")]:
    kernel = SE(use_derivatives=False)
    hp = {"length": np.array([0.001]), "noise": np.array([-5.0])}
    model = model_cls(kernel=kernel, hp=hp)
    model.train(x, Y)

    pred = model.predict(x_test)
    var = model.predict_variance(x_test)
    pred_arr = pred[0] if isinstance(pred, tuple) else pred
    var_arr = var[0] if isinstance(var, tuple) else var

    result = {
        "model": label,
        "train_X": x.tolist(),
        "train_Y": Y.tolist(),
        "test_X": x_test.tolist(),
        "predictions": pred_arr.flatten().tolist(),
        "variances": var_arr.flatten().tolist(),
        "hp": {
            k: v.tolist() if isinstance(v, np.ndarray) else float(v)
            for k, v in model.hp.items()
        },
    }
    if hasattr(model, "get_hyperprior_parameters"):
        a, b = model.get_hyperprior_parameters()
        result["hyperprior_a"] = float(a)
        result["hyperprior_b"] = float(b)

    fname = f"tests/reference/catlearn_{label.lower()}_cuh2.json"
    with open(fname, "w") as f:
        json.dump(result, f, indent=2)
    print(f"{label}: preds={pred_arr.flatten()}")
    print(f"  vars={var_arr.flatten()}")
    print(f"  hp={result['hp']}")
