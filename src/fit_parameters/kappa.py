# kappa: killing rate per tumor cell per unit TIL:tumor ratio (h^-1), from bulk killing at 48 h (ED Fig. 3a).
import numpy as np

from src.data import load_csv
from src.fit_parameters import save, slope_through_zero

kill = load_csv("paper/killing_48h.csv")
rho = kill["ratio_til_to_tumor"].to_numpy(float)
t = kill["hours"].to_numpy(float)
#Convert percent killed to the fraction surviving relative to no TILs
f = 1 - kill["kill_percent"].to_numpy(float) / 100

#f = exp(-kappa * rho * t)
#Taking logs gives a straight line through zero with slope -kappa
#x is rho*t --> unweighted least-squares slope through zero
kappa = -slope_through_zero(rho * t, np.log(f))

save("kappa", kappa, "h^-1", "data/paper/killing_48h.csv (ED Fig. 3a): 1:1, 2:1, 4:1 at 48 h",
     "ln f = -kappa * rho * t, least-squares slope through zero")
