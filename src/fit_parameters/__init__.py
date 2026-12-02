# One script per fitted parameter; each writes results/params/<name>.json, which src/model.py reads.
# Run from the repo root: python -m src.fit_parameters.<script>
import json

import numpy as np

from src.data import ROOT

PARAMS = ROOT / "results" / "params"


def slope_through_zero(x, y):
    # Unweighted least-squares slope of y = b x (no intercept)
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.sum(x * y) / np.sum(x**2))


def load(name):
    # Value stored in results/params/<name>.json (run that parameter's script first)
    return json.loads((PARAMS / f"{name}.json").read_text())["value"]


def save(name, value, unit, data, method):
    # Writes results/params/<name>.json: {name, value, unit, data, method}; value is a number or a dict
    PARAMS.mkdir(parents=True, exist_ok=True)
    path = PARAMS / f"{name}.json"
    path.write_text(json.dumps({"name": name, "value": value, "unit": unit, "data": data, "method": method}, indent=2) + "\n")
    shown = f"{value:.6g} {unit}" if isinstance(value, float) else f"{len(value)} entries"
    print(f"{name} = {shown} -> {path.relative_to(ROOT)}")
