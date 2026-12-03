# Knockout effects for the saturation + exhaustion model (src/model_w_saturation.py). Run killing.py first.
# Same method as knockouts.py (the original model), with two changes:
#   1. killing in the screen follows the saturation + exhaustion curve instead of a constant rate
#   2. essential genes (deplete without TILs) get s = 0 and can't count as a module's resistant knockout
# Writes s_g_w_saturation.json, p_m_w_saturation.json and essential.json; the original s_g.json and p_m.json are untouched.
import numpy as np
import pandas as pd

from src.data import load_modules, load_screen, load_supp_table
from src.fit_parameters import load, save
from src.model_w_saturation import integrated_killing

T_SCREEN = 48.0  # h, viability screen co-culture
FDR_CUT = 0.1  # our cut, not the paper's (Fig. 4d boxes other genes too)
#Essential = depleted more than 2-fold from day 7 to day 14 without TILs, FDR < 0.05 (Supp. Table 2a).
#The 2-fold cut keeps knockouts with a mild growth cost (STAT1, log2 -0.25) out of the essential set.
ESSENTIAL_FDR, ESSENTIAL_LOG2 = 0.05, -1.0

lfc, fdr = load_screen("lfc"), load_screen("fdr")  # genes x TIL:tumor ratio (1, 2, 4)

#Killing in the screen at each ratio: the Fig. 1b killing curve (saturation + exhaustion) scaled to the screen's TILs
x = load("potency_screen") * integrated_killing(lfc.columns.to_numpy(float), T_SCREEN, load("kappa0"), load("K"), load("delta"))

#Observed enrichment from the viability screen: ln e_g = ln2 * LFC (248 genes x rho = 1, 2, 4)
#A knockout killed at (1 + s_g) times the normal rate has ln e_g = -s_g * x --> least-squares slope through zero, per gene
s_g = -(np.log(2) * lfc) @ x / np.sum(x**2)

#Essential-gene filter. These knockouts deplete without any TILs, so few cells are left and their LFCs are noisy.
#They also grow slowly, so the co-culture costs them less ground than it costs normal cells: they look "resistant"
#even when T cells kill them normally. None of them replicates in the Perturb-CITE-seq co-culture
#(EVALUATION.md, B2), so their s_g is set to 0 (no evidence of a change in killing).
dropout = load_supp_table("2a").set_index("id")
essential = sorted(dropout.index[(dropout["neg|fdr"].astype(float) < ESSENTIAL_FDR)
                                 & (dropout["neg|lfc"].astype(float) < ESSENTIAL_LOG2)].intersection(s_g.index))
s_g[essential] = 0.0

#Modules of Fig. 4c,d (Supp. Table 6, 0-7); IFN-gamma-JAK/STAT is its own module (Fig. 4b), left out of that clustering
modules = pd.concat([load_modules(), pd.Series("JAK/STAT", index=["IFNGR1", "IFNGR2", "JAK1", "JAK2", "STAT1"])])

#R = the module's resistant knockouts: enriched in co-culture (LFC > 0) with MAGeCK FDR < FDR_CUT at the same ratio, any ratio,
#and not essential. MAGeCK ranks guides, so one enriched guide can pass FDR while the gene's LFC is negative (PUF60)
resistant = (fdr.lt(FDR_CUT) & lfc.gt(0)).any(axis=1) & ~lfc.index.isin(essential)

p_m = {}
for name, members in modules.groupby(modules).groups.items():
    kos = sorted(g for g in members if resistant.get(g, False))
    #p = mean s_g over those knockouts (mean, not sum: each knockout is a separate route to the same resistance)
    if kos:
        p_m[str(name)] = {"p": float(s_g[kos].mean()), "knockouts": kos}

save("s_g_w_saturation", {g: float(v) for g, v in s_g.items()}, "-",
     "viability screen LFC (Supp. Table 2g/k/o), TIL:tumor 1, 2, 4 at 48 h; kappa0, K, delta, potency_screen",
     f"ln e_g = ln2 * LFC = -s_g * killing(rho, 48 h), least-squares slope through zero per gene; "
     f"{len(essential)} essential genes (Supp. Table 2a, FDR < {ESSENTIAL_FDR}, log2 dropout < {ESSENTIAL_LOG2}) set to 0")
save("essential", essential, "-", "Supp. Table 2a (day 14 vs day 7 dropout, no TILs)",
     f"neg|fdr < {ESSENTIAL_FDR} and neg|lfc < {ESSENTIAL_LOG2}; their s_g is set to 0")
save("p_m_w_saturation", p_m, "-",
     f"s_g_w_saturation.json; modules: Supp. Table 6 + JAK/STAT; resistant = LFC > 0 and FDR < {FDR_CUT} at the same ratio, not essential",
     "mean s_g over the module's resistant knockouts; modules without one are left out")
