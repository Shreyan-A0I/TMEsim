# metrics and helpers shared by the validation, questions and ablation notebooks
# works with any model that has .kappa and .viability(rho, t, knockout)
import copy

import numpy as np
import pandas as pd

from src.data import ROOT, load_csv, load_screen

FIGURES = ROOT / "results" / "figures"
T_SCREEN = 48.0  # h, viability screen and competition assay

# fixed colour per TIL:tumor ratio and per knockout, same in every figure
RATIO_COLOURS = {0: "#8a8a8a", 0.25: "#257de0", 0.5: "#f47230", 1: "#00b894", 2: "#f2a600", 4: "#ee7fac"}
KO_COLOURS = {"sensitive": "#8a8a8a", "CD58": "#257de0", "B2M": "#f47230", "JAK/STAT": "#00b894",
              "HLA-A": "#f2a600", "CD274": "#ee7fac"}


def mae(obs, pred):
    return float(np.mean(np.abs(np.asarray(pred, float) - np.asarray(obs, float))))


def mae_ln(obs, pred):
    # mean |ln(pred/obs)|, so a miss at 0.2 counts like a miss at 2
    return mae(np.log(obs), np.log(pred))


def as_percent(m_ln):
    # typical % error for a mae_ln value
    return 100 * (np.exp(m_ln) - 1)


def save(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", dpi=200, bbox_inches="tight")


def fig1b():
    # fig. 1b bars after t0: ratio, hours, observed T/T0
    d = load_csv("digitized/fig1b.csv")
    d = d[d["hours"] > 0].rename(columns={"ratio_til_to_tumor": "ratio", "mean": "observed"})
    return d[["ratio", "hours", "observed"]].reset_index(drop=True)


def fit_kappa(model, data):
    # kappa that best fits ln(T/T0) in data (ratio, hours, observed); everything else in the model stays
    m = copy.copy(model)
    grid = np.linspace(0, 0.05, 5001)
    errors = []
    for k in grid:
        m.kappa = k
        errors.append(np.sum((np.log(m.viability(data["ratio"], data["hours"])) - np.log(data["observed"])) ** 2))
    m.kappa = float(grid[int(np.argmin(errors))])
    return m


def held_out_dose(model, data=None):
    # for each ratio: fit kappa on the other ratios, predict this one
    data = fig1b() if data is None else data
    out = []
    for ratio in sorted(r for r in data["ratio"].unique() if r > 0):
        test = data[data["ratio"] == ratio].copy()
        m = fit_kappa(model, data[data["ratio"] != ratio])
        test["kappa"] = m.kappa
        test["predicted"] = m.viability(test["ratio"], test["hours"])
        out.append(test)
    return pd.concat(out, ignore_index=True)


def predicted_lfc(model, knockout, rho, t=T_SCREEN):
    # log2 of knockout / control cells after co-culture, relative to no TILs
    ko = model.viability(rho, t, knockout) / model.viability(0, t, knockout)
    wt = model.viability(rho, t) / model.viability(0, t)
    return np.log2(ko / wt)


def held_out_lfc(model):
    # screen lfc for 248 knockouts at ratios 1, 2, 4: fit s on two ratios, predict the third
    lfc = load_screen("lfc")
    m = copy.copy(model)
    out = []
    for ratio in lfc.columns:
        train = [c for c in lfc.columns if c != ratio]
        x = m.kappa * np.array(train, float) * T_SCREEN
        s = -(np.log(2) * lfc[train]) @ x / np.sum(x**2)
        m.s_g = s.to_dict()
        m.p_m, m.module_of = {}, {}  # use each gene's own held-out s
        pred = [float(predicted_lfc(m, g, ratio)) for g in lfc.index]
        out.append(pd.DataFrame({"gene": lfc.index, "ratio": ratio, "observed": lfc[ratio].values, "predicted": pred}))
    return pd.concat(out, ignore_index=True)


def competition(model):
    # fig. 5f: arrayed knockout vs parental in one well, 48 h. not used in any fit
    d = load_csv("digitized/fig5f.csv")
    d = d[(d["ratio_til_to_tumor"] > 0) & (d["genotype"] != "control")]
    d = d.rename(columns={"ratio_til_to_tumor": "ratio", "log2_enrichment": "observed"})[["genotype", "ratio", "observed"]]
    d["predicted"] = [float(predicted_lfc(model, g, r)) for g, r in zip(d["genotype"], d["ratio"])]
    # most a knockout can enrich if it is never killed
    d["ceiling"] = [float(-np.log2(model.viability(r, T_SCREEN) / model.viability(0, T_SCREEN))) for r in d["ratio"]]
    return d.reset_index(drop=True)