# Runs every test on both models: python -m src.evaluation [--quick]
# Writes results/evaluation/: comparison.md (one table, both models), one CSV per test, figures/*.png
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data import ROOT
from src.evaluation import knockouts as K
from src.evaluation import population as P
from src.evaluation.models import MODELS, load_models
from src.fit_parameters import load
from src.fit_parameters.killing import fig1b_wells

OUT = ROOT / "results" / "evaluation"
FIG = OUT / "figures"
COLORS = {"Original": "#2a78d6", "Saturation + exhaustion": "#eb6834"}  # repo palette; checked for colour blindness
DATA_COLOR, GREY, INK = "#1baf7a", "#8a8a8a", "#222222"


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    ax.set_axisbelow(True)


def _ci(c):
    return f"[{c[0]:.2f}, {c[1]:.2f}]"


# ---- figures ------------------------------------------------------------------------------------------------------
def population_figure(models, pop, path):
    wells = fig1b_wells()
    y = wells["ln_f"].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]  # out-of-sample predictions only: the saturation model's come from refits with each time point held out
    lim = [y.min() - 0.2, 0.1]
    ax.plot(lim, lim, color=GREY, lw=1)
    for name, m in models.items():
        pred = P.predictions(m, wells, hold_out="t")
        ax.scatter(y, pred, s=36, color=COLORS[name], edgecolor="white", lw=1, zorder=3, label=name)
    ax.set(xlim=lim, ylim=lim, xlabel="observed ln f (Fig. 1b wells)", ylabel="predicted ln f (out of sample)",
           title="Survival vs no-TIL control")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    _style(ax)

    ax = axes[1]
    cols = ["RMSE, time point held out", "RMSE, ratio held out"]
    x = np.arange(len(cols))
    for j, (name, row) in enumerate(pop.iterrows()):
        v = row[cols].to_numpy(float)
        ci = np.array([row[c + ", 95% CI"] for c in cols])
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.36, color=COLORS[name], label=name)
        ax.errorbar(x + (j - 0.5) * 0.38, v, yerr=[v - ci[:, 0], ci[:, 1] - v], fmt="none", ecolor=INK, lw=1, capsize=2)
    ax.axhline(pop.attrs["noise floor"], color=GREY, ls="--", lw=1.5, label="replicate noise floor")
    ax.set_xticks(x, ["time point held out", "ratio held out"])
    ax.set(ylabel="RMSE of ln f", title="Held-out error (bars: 95% bootstrap CI)", ylim=(0, 0.33))
    ax.legend(frameon=False, fontsize=8, loc="upper center", ncol=3)
    _style(ax)

    ax = axes[2]
    ik = P.implied_kappa()
    for colour, (r, row) in zip(["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"], ik.iterrows()):
        ax.plot(row.index, row.values, "o-", color=colour, lw=2, ms=7, label=f"{r:g}:1")
    ax.axhline(load("kappa"), color=GREY, ls="--", lw=1.5, label="original model's κ")
    ax.set(xlabel="hours since TILs added", ylabel="implied κ = −ln f / (ρ t)", ylim=(0, None),
           title="Data: killing rate falls with time and dose")
    ax.legend(title="TIL:tumor", frameon=False, fontsize=8, loc="lower left", ncol=2)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def knockout_figure(models, cite, arrayed, path):
    obs, hit, pred = cite.attrs["observed"], cite.attrs["hit"], cite.attrs["predicted"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    ax = axes[0]
    for name in models:
        p = pred[name].to_numpy()
        lab = hit.to_numpy()[np.argsort(-p, kind="stable")]
        tpr = np.concatenate([[0], np.cumsum(lab) / lab.sum()])
        fpr = np.concatenate([[0], np.cumsum(~lab) / (~lab).sum()])
        ax.step(fpr, tpr, where="post", color=COLORS[name], lw=2, label=f"{name} (AUROC {cite.loc[name, 'AUROC']:.2f})")
    ax.plot([0, 1], [0, 1], color=GREY, ls="--", lw=1, label="random")
    ax.set(xlabel="false positive rate", ylabel="true positive rate", title="Ranking the CITE-seq resistance hits")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)

    ax = axes[1]  # precision as you go down each model's ranking: where the essential genes cost the original model
    n = 30
    for name in models:
        lab = hit.to_numpy()[np.argsort(-pred[name].to_numpy(), kind="stable")][:n]
        ax.plot(np.arange(1, n + 1), np.cumsum(lab), color=COLORS[name], lw=2, drawstyle="steps-post",
                label=f"{name} (AP {cite.loc[name, 'average precision']:.2f})")
    ax.set(xlabel="top-k knockouts by predicted resistance", ylabel="CITE-seq hits found", xlim=(1, n),
           title=f"Hits found in each model's top {n}")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    _style(ax)

    ax = axes[2]
    genes = list(arrayed.index)
    x = np.arange(len(genes))
    series = [(f"predicted slope ({name})", COLORS[name], name) for name in models] + [("observed slope", DATA_COLOR, "observed (Fig. 5f)")]
    for j, (col, colour, lab) in enumerate(series):
        ax.bar(x + (j - 1) * 0.27, arrayed[col], width=0.25, color=colour, label=lab)
    ax.axhline(0, color=INK, lw=0.8)
    ax.set_xticks(x, [f"{g} KO" for g in genes])
    ax.set(ylabel="log2 KO/parental per unit TIL ratio", title="Arrayed competition assay, 48 h")
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---- run ------------------------------------------------------------------------------------------------------------
def main(quick=False):
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for old in OUT.glob("*.csv"):  # clear tables from earlier layouts
        old.unlink()
    models = load_models()

    pop = P.fig1b_scores(models, n_boot=60 if quick else P.N_BOOT)
    ed3a = P.ed3a_scores(models)
    absolute = P.absolute_error(models)
    ablation = P.ablation()
    ceiling = K.screen_self_agreement()
    cite = K.cite_scores(models, n_boot=300 if quick else K.N_BOOT)
    sens = K.hit_threshold_sensitivity(models)
    top = K.top_resistant(models)
    prot = K.protein_scores(models)
    arrayed = K.arrayed_assay(models)

    tables = {"population_fig1b": pop, "population_ed3a": ed3a, "population_absolute_error": absolute,
              "population_ablation": ablation, "population_implied_kappa": P.implied_kappa(),
              "knockouts_screen_self_agreement": ceiling, "knockouts_cite": cite, "knockouts_hit_threshold": sens,
              "knockouts_top_resistant": top, "knockouts_protein": prot, "knockouts_protein_table": prot.attrs["table"],
              "knockouts_arrayed": arrayed}
    for name, t in tables.items():
        t.to_csv(OUT / f"{name}.csv")
    population_figure(models, pop, FIG / "population.png")
    knockout_figure(models, cite, arrayed, FIG / "knockouts.png")

    # One table, both models, every test. "in" = the model was fit on that data (in-sample).
    rows = []
    for name in models:
        p, c = pop.loc[name], cite.loc[name]
        insample = name != "Original"
        rows.append({
            "model": name,
            "Fig. 1b RMSE, all wells": f"{p['RMSE, all wells']:.3f}" + (" (in)" if insample else ""),
            "Fig. 1b RMSE, time held out": f"{p['RMSE, time point held out']:.3f} {_ci(p['RMSE, time point held out, 95% CI'])}",
            "Fig. 1b RMSE, ratio held out": f"{p['RMSE, ratio held out']:.3f} {_ci(p['RMSE, ratio held out, 95% CI'])}",
            "ED Fig. 3a RMSE (in)": f"{ed3a.loc[name, 'RMSE']:.3f}",
            "T/T0 RMSE, all bars": f"{absolute.loc[name, 'RMSE ln(T/T0), all bars']:.3f}",
            "CITE-seq AUROC": f"{c['AUROC']:.2f} {_ci(c['AUROC 95% CI'])}",
            "CITE-seq AP": f"{c['average precision']:.2f}",
            "essential genes in top 20": int(top.loc[name].iloc[0]),
            "protein-loss AUROC": f"{prot[name]:.2f}",
            "Fig. 5f obs/pred (B2M, CD58, CD274)": ", ".join(f"{v:.1f}" for v in arrayed[f"observed / predicted ({name})"]),
        })
    comparison = pd.DataFrame(rows).set_index("model").T
    comparison.to_csv(OUT / "comparison.csv")

    def block(df):
        try:
            return df.to_markdown(floatfmt=".3f")  # needs the tabulate package
        except ImportError:
            return "```\n" + df.to_string() + "\n```"

    fits = pd.DataFrame({name: info for name, (_, info) in MODELS.items()}).T.rename_axis("model")
    lines = ["# TMEsim evaluation: both models, same tests", "",
             "Generated by `python -m src.evaluation`; do not edit by hand. Lower RMSE is better; higher AUROC / AP is better.",
             "(in) = the model was fit on that data, so that number is in-sample.", "",
             "## What each model was fit on", "", block(fits), "",
             "## Comparison", "", block(comparison), "",
             f"Replicate noise floor on Fig. 1b: {pop.attrs['noise floor']:.3f}. "
             f"CITE-seq hits (z > {K.HIT_Z}): {', '.join(cite.attrs['hits'])}; random AP = {cite.attrs['random AP']:.3f}.", ""]
    for title, t in [("Fig. 1b", pop), ("ED Fig. 3a", ed3a), ("T/T0 against all Fig. 1b bars", absolute),
                     ("Ablation: which term of the saturation model matters (refit, held-out RMSE)", ablation),
                     ("Implied κ (rows: ratio, columns: hours)", P.implied_kappa()),
                     ("Ceiling: screen self-agreement", ceiling.to_frame()), ("CITE-seq replication", cite),
                     ("Hit-threshold sensitivity", sens), ("Top resistant knockouts", top),
                     ("Protein-loss knockouts", prot.attrs["table"]), ("Fig. 5f arrayed assay", arrayed)]:
        lines += [f"## {title}", "", block(t), ""]
    (OUT / "comparison.md").write_text("\n".join(lines))
    (OUT / "summary.md").unlink(missing_ok=True)
    (OUT / "headline.json").unlink(missing_ok=True)
    print(comparison.to_string())
    print(f"\nwrote {OUT.relative_to(ROOT)}/ (comparison.md, tables, figures/)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Run every TMEsim test on both models")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap draws (for a fast check)")
    main(**vars(ap.parse_args()))
