# Population killing tests: how well each model predicts tumor survival under TILs, with no knockout.
#
# Data
#   Fig. 1b    45 wells with TILs: ratios 0.25-4 x 24/48/72 h x 3 wells (plus no-TIL wells for growth)
#   ED Fig. 3a bulk killing at 48 h, ratios 1, 2, 4 (the viability screen's co-culture)
#
# Fairness rule: a model is only scored out-of-sample on data it was not fit to.
#   Original:   nothing fit on Fig. 1b, so its Fig. 1b predictions are already out-of-sample.
#   Saturation: fit on Fig. 1b, so it is refit with part of Fig. 1b held out (cross-validation) and scored on that part.
import copy

import numpy as np
import pandas as pd

from src.data import load_csv
from src.evaluation.models import ln_survival
from src.fit_parameters.killing import fig1b_wells, fit
from src.model_w_saturation import Model as SaturationModel

RNG_SEED = 0
N_BOOT = 300


def _rmse(e):
    return float(np.sqrt(np.mean(np.square(e))))


def noise_floor():
    # How far single wells sit from their own condition mean (unbiased): the best RMSE any model could reach
    w = fig1b_wells()
    groups = w.groupby(["rho", "t"])["ln_f"]
    resid = w["ln_f"] - groups.transform("mean")
    return _rmse(resid) * np.sqrt(len(w) / (len(w) - groups.ngroups))


def _refit(model, wells):
    # Copy of a saturation model with kappa0, K, delta refit on these wells (same fit as src/fit_parameters/killing.py)
    m = copy.copy(model)
    (m.kappa0, m.K, m.delta), _ = fit(wells["rho"].to_numpy(float), wells["t"].to_numpy(float), wells["ln_f"].to_numpy())
    return m


def predictions(model, wells, hold_out=None):
    # Predicted ln f for every well. hold_out = "t" or "rho": for the saturation model, each time point (or ratio)
    # is predicted by a copy refit on the other time points (ratios). The original model is never refit.
    if hold_out is None or not isinstance(model, SaturationModel):
        return ln_survival(model, wells["rho"].to_numpy(float), wells["t"].to_numpy(float))
    pred = np.empty(len(wells))
    for level in wells[hold_out].unique():
        test = (wells[hold_out] == level).to_numpy()
        m = _refit(model, wells[~test])
        pred[test] = ln_survival(m, wells.loc[test, "rho"].to_numpy(float), wells.loc[test, "t"].to_numpy(float))
    return pred


def _resample(wells, rng):
    # Bootstrap: resample wells within each (ratio, time) condition, keeping the design
    idx = [rng.choice(ix, size=len(ix), replace=True) for ix in wells.groupby(["rho", "t"]).indices.values()]
    return wells.iloc[np.concatenate(idx)].reset_index(drop=True)


def fig1b_scores(models, n_boot=N_BOOT):
    # Out-of-sample RMSE of ln f on Fig. 1b, three ways: all wells (in-sample for the saturation model), a time point
    # held out, a ratio held out. 95% CIs from resampling wells. Also R^2, rank agreement and bias on all wells.
    wells = fig1b_wells()
    y = wells["ln_f"].to_numpy()
    rng = np.random.default_rng(RNG_SEED)
    boots = [_resample(wells, rng) for _ in range(n_boot)]
    rows = []
    for name, model in models.items():
        fit_here = isinstance(model, SaturationModel)
        pred = predictions(model, wells)
        row = {"model": name, "fit on Fig. 1b?": "yes (3 params)" if fit_here else "no",
               "RMSE, all wells": _rmse(pred - y),  # in-sample for a model fit on Fig. 1b
               "R2": 1 - np.sum((pred - y) ** 2) / np.sum((y - y.mean()) ** 2),
               "Spearman": float(pd.Series(pred).corr(pd.Series(y), method="spearman")),
               "bias (pred - obs)": float(np.mean(pred - y))}
        for label, key in [("time point held out", "t"), ("ratio held out", "rho")]:
            row[f"RMSE, {label}"] = _rmse(predictions(model, wells, key) - y)
            b = [_rmse(predictions(model, bw, key) - bw["ln_f"].to_numpy()) for bw in boots]
            row[f"RMSE, {label}, 95% CI"] = (float(np.quantile(b, 0.025)), float(np.quantile(b, 0.975)))
        rows.append(row)
    out = pd.DataFrame(rows).set_index("model")
    out.attrs["noise floor"] = noise_floor()
    return out


def ed3a_scores(models):
    # ED Fig. 3a: survival at 48 h, ratios 1/2/4, with the screen's TILs.
    # In-sample for both: the original's kappa and the saturation model's potency (1 number) were fit here.
    # For the saturation model the *shape* across ratios still comes from Fig. 1b, so this checks that it transfers.
    kill = load_csv("paper/killing_48h.csv")
    rho, t = kill["ratio_til_to_tumor"].to_numpy(float), kill["hours"].to_numpy(float)
    obs = np.log(1 - kill["kill_percent"].to_numpy(float) / 100)
    rows = []
    for name, model in models.items():
        potency = getattr(model, "potency_screen", None)
        pred = ln_survival(model, rho, t, potency=potency)
        rows.append({"model": name, "fit here": "potency only (1 number)" if potency is not None else "kappa (1 number)",
                     **{f"error at {r:g}:1": float(p - o) for r, p, o in zip(rho, pred, obs)}, "RMSE": _rmse(pred - obs)})
    return pd.DataFrame(rows).set_index("model")


def absolute_error(models):
    # The number each model outputs, T(t)/T0, against all 18 Fig. 1b bars (incl. no TILs), split into
    # the growth part (no-TIL bars) and the killing part (ln f). Growth is the same r in both models.
    d = load_csv("digitized/fig1b.csv")
    d = d[d["hours"] > 0]
    rho, t = d["ratio_til_to_tumor"].to_numpy(float), d["hours"].to_numpy(float)
    rows = []
    for name, model in models.items():
        err = np.log(model.viability(rho, t)) - np.log(d["mean"].to_numpy())
        no_til = rho == 0
        rows.append({"model": name, "RMSE ln(T/T0), all bars": _rmse(err), "RMSE, no-TIL bars (growth only)": _rmse(err[no_til])})
    return pd.DataFrame(rows).set_index("model")


def implied_kappa():
    # Data diagnostic, no model: -ln f / (rho t) per condition. Constant if killing is a constant rate (original model).
    # Falling with time = exhaustion; falling with ratio = saturation.
    m = fig1b_wells().groupby(["rho", "t"])["ln_f"].mean().reset_index()
    m["implied kappa"] = -m["ln_f"] / (m["rho"] * m["t"])
    return m.pivot(index="rho", columns="t", values="implied kappa")


# ---- ablation: which term of the saturation model does the work? --------------------------------------------------
def _form(p, rho, t, sat, exh):
    k, rest = p[0], list(p[1:])
    K = rest.pop(0) if sat else np.inf
    d = rest.pop(0) if exh else None
    dose = rho / (1 + rho / K)
    return -k * dose * ((1 - np.exp(-d * t)) / d if exh else t)


def ablation():
    # Refit the killing formula with each term switched on/off; score with a time point / a ratio held out.
    from scipy.optimize import least_squares
    wells = fig1b_wells()
    y = wells["ln_f"].to_numpy()
    rows = []
    for label, sat, exh in [("constant rate (refit)", False, False), ("+ saturation", True, False),
                            ("+ exhaustion", False, True), ("+ saturation + exhaustion", True, True)]:
        x0 = [0.015] + ([5.0] if sat else []) + ([0.01] if exh else [])

        def fit_on(w):
            return least_squares(lambda p: _form(p, w["rho"].to_numpy(float), w["t"].to_numpy(float), sat, exh) - w["ln_f"].to_numpy(),
                                 x0, bounds=(1e-6, np.inf)).x

        row = {"killing formula": label, "params": len(x0)}
        for name, key in [("time point held out", "t"), ("ratio held out", "rho")]:
            pred = np.empty(len(y))
            for level in wells[key].unique():
                test = (wells[key] == level).to_numpy()
                p = fit_on(wells[~test])
                pred[test] = _form(p, wells.loc[test, "rho"].to_numpy(float), wells.loc[test, "t"].to_numpy(float), sat, exh)
            row[f"RMSE, {name}"] = _rmse(pred - y)
        rows.append(row)
    return pd.DataFrame(rows).set_index("killing formula")
