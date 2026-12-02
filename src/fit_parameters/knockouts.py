# s_g per screened knockout (248 genes) and p_m per module, from the viability screen. Run kappa.py first.
import numpy as np
import pandas as pd

from src.data import load_modules, load_screen
from src.fit_parameters import load, save

T_SCREEN = 48.0  # h, viability screen co-culture
FDR_CUT = 0.1  # our cut, not the paper's (Fig. 4d boxes other genes too)

kappa = load("kappa")
lfc, fdr = load_screen("lfc"), load_screen("fdr")  # genes x TIL:tumor ratio (1, 2, 4)

#Observed enrichment from the viability screen: ln e_g = ln2 * LFC (248 genes x rho = 1, 2, 4)
#ln e_g = -s_g * kappa * rho * t --> unweighted least-squares slope through zero, as for kappa
x = kappa * lfc.columns.to_numpy(float) * T_SCREEN
s_g = -(np.log(2) * lfc) @ x / np.sum(x**2)

#Modules of Fig. 4c,d (Supp. Table 6, 0-7); IFN-gamma-JAK/STAT is its own module (Fig. 4b), left out of that clustering
modules = pd.concat([load_modules(), pd.Series("JAK/STAT", index=["IFNGR1", "IFNGR2", "JAK1", "JAK2", "STAT1"])])

#R = the module's resistant knockouts: enriched in co-culture (LFC > 0) with MAGeCK FDR < FDR_CUT at the same ratio, any ratio
#MAGeCK ranks guides, so one enriched guide can pass FDR while the gene's LFC is negative (PUF60)
resistant = (fdr.lt(FDR_CUT) & lfc.gt(0)).any(axis=1)

p_m = {}
for name, members in modules.groupby(modules).groups.items():
    kos = sorted(g for g in members if resistant.get(g, False))
    #p = mean s_g over those knockouts (mean, not sum: each knockout is a separate route to the same resistance)
    if kos:
        p_m[str(name)] = {"p": float(s_g[kos].mean()), "knockouts": kos}

save("s_g", {g: float(v) for g, v in s_g.items()}, "-",
     "viability screen LFC (Supp. Table 2h/l/p), TIL:tumor 1, 2, 4 at 48 h; kappa.json",
     "ln e_g = ln2 * LFC = -s_g * kappa * rho * t, least-squares slope through zero per gene")
save("p_m", p_m, "-",
     f"s_g.json; modules: Supp. Table 6 + JAK/STAT; resistant = LFC > 0 and FDR < {FDR_CUT} at the same ratio",
     "mean s_g over the module's resistant knockouts; modules without one are left out")
