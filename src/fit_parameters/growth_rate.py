# r: net tumor growth rate (division minus background death, h^-1), from Fig. 1b without TILs.
import numpy as np

from src.fit_parameters import save, slope_through_zero

#Fig. 1b, melanoma line 2686, no TILs (rho = 0)
#The time-zero value is for a normalization reference, it's not an actual replicate
t_growth = np.array([0., 24., 48., 72.])
T_relative = np.array([1., 1.05, 1.40, 2.40])

#With no killing, T/T0 = exp(r*t), so log(T/T0) = r*t
#Estimated r using the zero-intercept least-squares approach from the figure
r = slope_through_zero(t_growth, np.log(T_relative))

save("r", r, "h^-1", "Fig. 1b, ratio 0, T/T0 = 1, 1.05, 1.40, 2.40 at 0, 24, 48, 72 h",
     "ln(T/T0) = r * t, least-squares slope through zero")
