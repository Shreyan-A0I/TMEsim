# Viability ratio T(t)/T0 of a tumor under TIL pressure; fitted parameters come from src/fit_parameters.
import argparse

import numpy as np

from src.fit_parameters import load


class Model:
    # Tumor whose cells all carry one knockout (or none). Killing per tumor cell = kappa * rho * (1 + s).
    def __init__(self):
        self.r = load("r")  # h^-1, net growth (division minus background death), same for every knockout
        self.kappa = load("kappa")  # h^-1, killing per tumor cell per unit TIL:tumor ratio
        self.s_g = load("s_g")  # gene -> s, all 248 screened knockouts
        self.p_m = load("p_m")  # module -> {p, knockouts}, modules with a resistant knockout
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
            return self.s_g[knockout]  # screened gene outside the modules: its own s_g
        raise KeyError(f"{knockout!r}: not a screened gene or a module ({', '.join(self.p_m)})")

    def net_rate(self, rho, knockout=None):
        # rho: TIL:tumor ratio at the start. Returns lambda (h^-1): > 0 the tumor grows, < 0 it shrinks
        return self.r - self.kappa * np.asarray(rho, float) * (1 + self.s(knockout))

    def viability(self, rho, t, knockout=None):
        # rho: TIL:tumor ratio, t: hours since TILs were added (numbers or arrays). Returns T(t)/T0.
        #dT/dt = lambda*T with lambda constant --> T(t) = T0*exp(lambda*t); T0 cancels in the ratio
        return np.exp(self.net_rate(rho, knockout) * np.asarray(t, float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Viability ratio T(t)/T0 of a tumor under TIL pressure")
    parser.add_argument("--rho", type=float, required=True, help="TIL:tumor ratio, e.g. 2")
    parser.add_argument("--t", type=float, required=True, help="hours since TILs were added")
    parser.add_argument("--knockout", default=None, help="gene or module; omit for a sensitive tumor")
    args = parser.parse_args()
    model = Model()
    print(f"s = {model.s(args.knockout):+.3f}, viability T(t)/T0 = {model.viability(args.rho, args.t, args.knockout):.4f}")
