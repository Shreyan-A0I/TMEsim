# Saturation + exhaustion model: the original model (src/model.py) with its two weakest assumptions fixed.
#   Original: TILs kill at one constant rate, and twice the TILs kill twice as fast.
#   Here:     TILs tire out over time (exhaustion), and extra TILs help less and less (saturation).
# Same interface as src/model.py. Fitted parameters come from src/fit_parameters/killing.py and knockouts_w_saturation.py.
#
#   dT/dt = (r - k(t)) * T
#   k(t)  = kappa0 * rho / (1 + rho / K) * exp(-delta * t) * (1 + s) * potency
#
#   r       net tumor growth (division minus background death)
#   kappa0  killing rate per unit TIL:tumor ratio when TILs are added
#   K       saturation: doubling the TILs less than doubles killing once rho nears K
#   delta   exhaustion: TILs kill less over time (half-life ln2 / delta)
#   s       knockout effect on killing: 0 sensitive, < 0 resistant (-1 never killed), > 0 sensitized
#   potency strength of this TIL batch relative to Fig. 1b (TIL expansions differ between experiments)
import argparse

import numpy as np

from src.fit_parameters import load


def integrated_killing(rho, t, kappa0, K, delta):
    # Total killing per tumor cell from 0 to t (dimensionless) = -ln(survival relative to no TILs).
    # Killing rate kappa0 * rho/(1 + rho/K) * exp(-delta t), integrated over time.
    # Also used by the fit scripts (killing.py, knockouts_w_saturation.py), so there is one copy of the formula.
    rho, t = np.asarray(rho, float), np.asarray(t, float)
    return kappa0 * rho / (1 + rho / K) * (1 - np.exp(-delta * t)) / delta


class Model:
    # Tumor whose cells all carry one knockout (or none).
    def __init__(self):
        self.r = load("r")  # h^-1, net growth, same for every knockout
        self.kappa0 = load("kappa0")  # h^-1, killing per tumor cell per unit TIL:tumor ratio at t = 0 (Fig. 1b)
        self.K = load("K")  # -, TIL:tumor ratio scale of saturation (Fig. 1b)
        self.delta = load("delta")  # h^-1, exhaustion rate of TIL killing (Fig. 1b)
        self.potency_screen = load("potency_screen")  # -, viability-screen TILs relative to Fig. 1b (ED Fig. 3a)
        self.s_g = load("s_g_w_saturation")  # gene -> s, all 248 screened knockouts (essential genes set to 0)
        self.p_m = load("p_m_w_saturation")  # module -> {p, knockouts}, modules with a resistant knockout
        #Knockouts of one module are separate routes to the same resistance, so a module's resistant knockout takes its p
        self.module_of = {g: m for m, v in self.p_m.items() for g in v["knockouts"]}

    def s(self, knockout=None):
        # knockout: gene ("B2M"), module ("JAK/STAT", "2") or None. Returns relative change in killing:
        # 0 sensitive, < 0 resistant (-1 never killed), > 0 sensitized
        if knockout in (None, ""):
            return 0.0
        knockout = str(knockout)
        if knockout in self.p_m:
            return self.p_m[knockout]["p"]
        if knockout in self.module_of:
            return self.p_m[self.module_of[knockout]]["p"]
        if knockout in self.s_g:
            return self.s_g[knockout]  # screened gene outside the modules: its own s_g (0 for essential genes)
        raise KeyError(f"{knockout!r}: not a screened gene or a module ({', '.join(self.p_m)})")

    def killing(self, rho, t, knockout=None, potency=1.0):
        # Total killing per tumor cell from 0 to t (= -ln of survival relative to no TILs). rho: TIL:tumor ratio at the
        # start, t: hours. Killing rate kappa0*rho/(1+rho/K) decays as exp(-delta t); integrating it gives the
        # (1 - exp(-delta t))/delta factor. The knockout scales it by (1 + s), the TIL batch by potency.
        base = integrated_killing(rho, t, self.kappa0, self.K, self.delta)
        return potency * (1 + self.s(knockout)) * base

    def viability(self, rho, t, knockout=None, potency=1.0):
        # rho: TIL:tumor ratio, t: hours since TILs were added (numbers or arrays). Returns T(t)/T0.
        # Growth adds r*t to ln T, killing removes killing(); T0 cancels in the ratio.
        # potency = 1 for Fig. 1b TILs; use self.potency_screen for the viability-screen TILs (ED Fig. 3a).
        return np.exp(self.r * np.asarray(t, float) - self.killing(rho, t, knockout, potency))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Viability ratio T(t)/T0, saturation + exhaustion model")
    parser.add_argument("--rho", type=float, required=True, help="TIL:tumor ratio, e.g. 2")
    parser.add_argument("--t", type=float, required=True, help="hours since TILs were added")
    parser.add_argument("--knockout", default=None, help="gene or module; omit for a sensitive tumor")
    parser.add_argument("--potency", type=float, default=1.0, help="TIL strength relative to Fig. 1b (default 1)")
    args = parser.parse_args()
    model = Model()
    v = model.viability(args.rho, args.t, args.knockout, args.potency)
    print(f"s = {model.s(args.knockout):+.3f}, viability T(t)/T0 = {v:.4f}")
