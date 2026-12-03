# kappa0, K, delta: killing by TILs with saturation and exhaustion, from Fig. 1b (time course with TILs).
# potency_screen: how strongly the viability-screen TILs killed, relative to Fig. 1b, from ED Fig. 3a.
#
# Killing per tumor cell at time t (h^-1):
#     kappa0 * rho / (1 + rho / K) * exp(-delta * t)
#       kappa0  killing rate per unit TIL:tumor ratio at the start (h^-1)
#       K       saturation: more TILs help less once rho approaches K (crowding / time spent per kill).
#               Form from Gadhamsetty et al. 2014 (Biophys J 106:1780): CTL killing saturates with CTL density.
#       delta   exhaustion: each TIL's killing decays as exp(-delta t); half-life = ln2 / delta (h)
#
# Integrating killing from 0 to t gives the survival relative to no TILs (growth cancels):
#     ln f(rho, t) = -kappa0 * rho / (1 + rho / K) * (1 - exp(-delta * t)) / delta
# All three are fit together by least squares on ln f of the 45 Fig. 1b wells with TILs (5 ratios x 3 times x 3 wells).
#
# Run from the repo root: python -m src.fit_parameters.killing
# src/evaluation reuses fig1b_wells() and fit() to refit the model on parts of the data (cross-validation).
import numpy as np
from scipy.optimize import least_squares

from src.data import load_csv
from src.fit_parameters import save, slope_through_zero
from src.model_w_saturation import integrated_killing


def fig1b_wells():
    # One row per Fig. 1b well with TILs: rho, t, ln_f. Survival f = well / mean of the no-TIL wells at the same time.
    fig1b = load_csv("digitized/fig1b.csv")
    no_til = fig1b[fig1b["ratio_til_to_tumor"] == 0].set_index("hours")[["rep1", "rep2", "rep3"]].mean(axis=1)
    til = fig1b[(fig1b["ratio_til_to_tumor"] > 0) & (fig1b["hours"] > 0)]
    wells = til.melt(id_vars=["ratio_til_to_tumor", "hours"], value_vars=["rep1", "rep2", "rep3"], value_name="T")
    wells["ln_f"] = np.log(wells["T"].to_numpy() / no_til.loc[wells["hours"]].to_numpy())
    return wells.rename(columns={"ratio_til_to_tumor": "rho", "hours": "t"})[["rho", "t", "ln_f"]].reset_index(drop=True)


def fit(rho, t, ln_f):
    # Least squares on ln f; start from the earlier mass-action fit's scale; all parameters kept positive.
    # Returns (kappa0, K, delta) and the RMSE in ln f.
    res = least_squares(lambda p: -integrated_killing(rho, t, *p) - ln_f, x0=[0.015, 5.0, 0.01], bounds=(1e-6, np.inf))
    return tuple(float(v) for v in res.x), float(np.sqrt(np.mean(res.fun**2)))


if __name__ == "__main__":
    wells = fig1b_wells()
    (kappa0, K, delta), rmse = fit(wells["rho"].to_numpy(float), wells["t"].to_numpy(float), wells["ln_f"].to_numpy())

    #Potency of the viability-screen TILs (ED Fig. 3a, 48 h): one scale c so that c * integrated killing matches -ln f.
    #TIL expansions differ between experiments, so the shape is shared but the strength is not.
    kill = load_csv("paper/killing_48h.csv")
    H_ed3a = integrated_killing(kill["ratio_til_to_tumor"].to_numpy(float), kill["hours"].to_numpy(float), kappa0, K, delta)
    potency_screen = slope_through_zero(H_ed3a, -np.log(1 - kill["kill_percent"].to_numpy(float) / 100))

    source = "data/digitized/fig1b.csv, 45 wells with TILs (ratios 0.25-4, 24-72 h)"
    method = f"ln f = -kappa0 rho/(1+rho/K) (1-exp(-delta t))/delta, joint least squares, RMSE {rmse:.3f} in ln f"
    save("kappa0", kappa0, "h^-1", source, method)
    save("K", K, "-", source, method)
    save("delta", delta, "h^-1", source, method + f"; half-life ln2/delta = {np.log(2) / delta:.0f} h")
    save("potency_screen", potency_screen, "-", "data/paper/killing_48h.csv (ED Fig. 3a): 1:1, 2:1, 4:1 at 48 h",
         "-ln f = c * integrated killing (Fig. 1b parameters), least-squares slope through zero")
