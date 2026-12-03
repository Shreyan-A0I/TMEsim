# Knockout tests: how well each model's knockout effects (model.s) predict data the knockout fits never saw.
#
# Data (none used to fit either model's knockout effects)
#   Perturb-CITE-seq cell counts   separate co-culture (2:1, 48 h): each knockout's share, co-culture vs IFNγ arm
#   Perturb-CITE-seq protein       separate modality: knockouts that lose HLA-A, PD-L1 or CD58 before TILs
#   Fig. 5f                        separate arrayed assay: B2M, CD58, CD274 knockouts vs parental cells, 0.5-4:1, 48 h
#
# Two reference points per test: a null model (no knockout changes killing) and, for the screen, how well the
# screen agrees with itself (no model fit to it can agree with another assay better than that).
import csv
import gzip

import numpy as np
import pandas as pd

from src.data import CONTROL_TARGETS, SCP, guide_target, load_cell_counts, load_csv, load_metadata, load_screen, load_supp_table
from src.evaluation.models import ln_enrichment
from src.fit_parameters import load

T = 48.0  # h, all three assays
CITE_RATIO = 2.0  # TIL:tumor in the Perturb-CITE-seq co-culture
HIT_Z = 2.5  # a knockout is an independent resistance hit if its CITE-seq enrichment z > 2.5 (fixed before scoring)
PROTEIN_LOSS = -0.5  # mean ln-scale protein shift vs control guides that counts as losing a recognition protein
RNG_SEED = 0
N_BOOT = 2000


# ---- metrics ----------------------------------------------------------------------------------------------------------
def auroc(score, label):
    # Chance that a random hit scores above a random non-hit (ties count 1/2); 0.5 = random, 1 = perfect
    score, label = np.asarray(score, float), np.asarray(label, bool)
    ranks = pd.Series(score).rank().to_numpy()
    n1, n0 = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def average_precision(score, label):
    # Mean precision at each hit when genes are ranked by score; random ranking = share of hits
    lab = np.asarray(label, bool)[np.argsort(-np.asarray(score, float), kind="stable")]
    hits = np.cumsum(lab)
    return float(np.sum((hits / np.arange(1, len(lab) + 1))[lab]) / lab.sum())


def _ci(stat, label, rng, n_boot=N_BOOT):
    # 95% CI from resampling genes, hits and non-hits separately (every resample keeps the same number of hits)
    pos, neg = np.flatnonzero(label), np.flatnonzero(~label)
    vals = [stat(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])) for _ in range(n_boot)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


# ---- data -------------------------------------------------------------------------------------------------------------
def cite_enrichment():
    # Observed ln e per knockout and its Poisson SE: share in co-culture vs IFNγ arm, relative to control guides
    counts = load_cell_counts()
    cc = counts.loc[sorted(CONTROL_TARGETS)].sum()
    n = counts.drop(index=sorted(CONTROL_TARGETS))
    ln_e = np.log(n["Co-culture"] / cc["Co-culture"]) - np.log(n["IFNγ"] / cc["IFNγ"])
    se = np.sqrt(1 / n["Co-culture"] + 1 / n["IFNγ"] + 1 / cc["Co-culture"] + 1 / cc["IFNγ"])
    return pd.DataFrame({"ln_e": ln_e, "se": se, "z": ln_e / se})


def protein_shifts():
    # Mean ln-scale shift of HLA-A, PD-L1 (CD274) and CD58 per knockout vs control guides, IFNγ arm (before TILs)
    keep, vals = ["HLA_A", "CD274", "CD58"], {}
    with gzip.open(SCP / "Protein_expression.csv.gz", "rt") as f:
        reader = csv.reader(f)
        cells = next(reader)[1:]
        for row in reader:
            name = row[0].removesuffix(" protein")
            if name in keep:
                vals[name] = np.asarray(row[1:], dtype=np.float32)
    prot = pd.DataFrame(vals, index=cells)
    meta = load_metadata()
    meta = meta[(meta["MOI"] == 1) & (meta["condition"] == "IFNγ")]
    target = meta["sgRNA"].map(guide_target)
    prot = prot.loc[meta.index]
    ctrl = target.isin(CONTROL_TARGETS).to_numpy()
    return prot[~ctrl].groupby(target[~ctrl].to_numpy()).mean() - prot[ctrl].mean()


def _predicted_ln_e(model, genes, rho, potency=None):
    # The model's ln e for each gene at one ratio and 48 h, straight from model.viability()
    return pd.Series([float(ln_enrichment(model, g, rho, T, potency)) for g in genes], index=genes)


# ---- ceiling: how well does the screen agree with itself? ---------------------------------------------------------
def screen_self_agreement():
    # Both models' knockout effects come from this screen, so this caps any genome-wide correlation with other data.
    # s ~ ln e / ratio under a constant-rate model; Spearman ignores the scale.
    lfc = load_screen("lfc")
    per_ratio = lfc.div(lfc.columns.to_numpy(float), axis=1)
    sheets = {1: "2h", 2: "2l", 4: "2p"}
    guides = pd.concat({r: load_supp_table(s).set_index("sgrna")[["Gene", "LFC"]] for r, s in sheets.items()}, axis=1)
    gene = guides[(1, "Gene")]
    s_guide = sum(guides[(r, "LFC")].astype(float) / r for r in sheets) / 3
    s_guide = s_guide[~gene.isin(CONTROL_TARGETS)]
    gene = gene[s_guide.index]
    rng = np.random.default_rng(RNG_SEED)
    groups = [v.to_numpy() for _, v in s_guide.groupby(gene) if len(v) >= 2]
    rs = []
    for _ in range(200):
        a, b = zip(*[(v[i], np.median(np.delete(v, i))) for v in groups for i in [rng.integers(len(v))]])
        rs.append(pd.Series(a).corr(pd.Series(b), method="spearman"))
    return pd.Series({"1:1 arm vs 2:1 + 4:1 arms": per_ratio[1].corr(per_ratio[[2, 4]].mean(axis=1), method="spearman"),
                      "2:1 arm vs 4:1 arm": per_ratio[2].corr(per_ratio[4], method="spearman"),
                      "one guide vs the gene's other guides": float(np.mean(rs))}, name="Spearman over 248 genes")


# ---- tests ------------------------------------------------------------------------------------------------------------
def cite_scores(models, hit_z=HIT_Z, n_boot=N_BOOT):
    # Does each model rank the independent CITE-seq hits first, and how big are its predicted effects?
    #   AUROC, average precision: ranking of hits (z > hit_z) by predicted ln e
    #   calibration slope: observed ln e regressed on predicted (through 0, weights 1/SE^2); 1 = right size.
    #     Uses each model's default TIL strength; the CITE-seq TILs' own strength is unknown, so read this loosely.
    #   skill: 1 - weighted squared error / that of the null model (ln e = 0); > 0 = better than "no effect"
    cite = cite_enrichment()
    genes = cite.index
    obs, w = cite["ln_e"].to_numpy(), 1 / cite["se"].to_numpy() ** 2
    hit = (cite["z"] > hit_z).to_numpy()
    rng = np.random.default_rng(RNG_SEED)
    rows, preds = [], {}
    for name, model in models.items():
        pred = _predicted_ln_e(model, genes, CITE_RATIO).to_numpy()
        preds[name] = pred

        def skill(i, pred=pred):
            return 1 - np.sum(w[i] * (obs[i] - pred[i]) ** 2) / np.sum(w[i] * obs[i] ** 2)

        rows.append({"model": name, "AUROC": auroc(pred, hit), "AUROC 95% CI": _ci(lambda i: auroc(pred[i], hit[i]), hit, rng, n_boot),
                     "average precision": average_precision(pred, hit),
                     "calibration slope": float(np.sum(w * pred * obs) / np.sum(w * pred**2)),
                     "skill vs null": skill(np.arange(len(obs))), "skill 95% CI": _ci(skill, hit, rng, n_boot),
                     "Spearman, all genes": float(pd.Series(pred).corr(pd.Series(obs), method="spearman"))})
    out = pd.DataFrame(rows).set_index("model")
    out.attrs.update({"hits": list(genes[hit]), "random AP": float(hit.mean()), "observed": cite,
                      "predicted": pd.DataFrame(preds, index=genes), "hit": pd.Series(hit, index=genes)})
    return out


def hit_threshold_sensitivity(models):
    # Same ranking scores with stricter and looser hit definitions
    cols = {}
    for z in (2.0, 2.5, 3.0):
        s = cite_scores(models, hit_z=z, n_boot=50)
        cols[f"z > {z} ({len(s.attrs['hits'])} hits)"] = [f"{a:.2f} / {p:.2f}" for a, p in zip(s["AUROC"], s["average precision"])]
    return pd.DataFrame(cols, index=list(models)).rename_axis("AUROC / AP")


def top_resistant(models, top=20):
    # The model's 20 most resistant knockouts, and how many are essential genes (deplete without TILs, Supp. Table 2a).
    # Their apparent resistance is a growth artifact; none of them is a CITE-seq hit.
    essential = set(load("essential"))
    rows = []
    for name, model in models.items():
        s = pd.Series({g: model.s(g) for g in load("s_g")}).sort_values()
        topg = list(s.index[:top])
        rows.append({"model": name, f"essential genes in top {top}": sum(g in essential for g in topg), "top 10": ", ".join(topg[:10])})
    return pd.DataFrame(rows).set_index("model")


def protein_scores(models):
    # Knockouts that lose HLA-A, PD-L1 or CD58 (shift < PROTEIN_LOSS) should be resistant: AUROC of -s for that group
    shifts = protein_shifts()
    genes = [g for g in shifts.index if g in load("s_g")]
    loss = (shifts.loc[genes] < PROTEIN_LOSS).any(axis=1).to_numpy()
    scores = pd.Series({name: auroc([-m.s(g) for g in genes], loss) for name, m in models.items()}, name="AUROC")
    table = shifts.loc[np.asarray(genes)[loss]].round(2)
    for name, m in models.items():
        table[f"s ({name})"] = [round(m.s(g), 3) for g in table.index]
    scores.attrs["table"] = table
    return scores


def arrayed_assay(models):
    # Fig. 5f: log2(KO / parental) vs no TILs. Both models predict it grows linearly-ish with the ratio;
    # compare the slope per unit ratio (least squares through 0 over ratios 0.5-4).
    f = load_csv("digitized/fig5f.csv")
    f = f[(f["ratio_til_to_tumor"] > 0) & (f["genotype"] != "control")]
    rows = []
    for g, d in f.groupby("genotype", sort=False):
        rho = d["ratio_til_to_tumor"].to_numpy(float)
        obs = d["log2_enrichment"].to_numpy(float)
        row = {"knockout": g, "observed slope": float(np.sum(rho * obs) / np.sum(rho**2))}
        for name, m in models.items():
            pred = np.array([float(ln_enrichment(m, g, r, T)) for r in rho]) / np.log(2)
            row[f"predicted slope ({name})"] = float(np.sum(rho * pred) / np.sum(rho**2))
        rows.append(row)
    out = pd.DataFrame(rows).set_index("knockout")
    for name in models:
        out[f"observed / predicted ({name})"] = out["observed slope"] / out[f"predicted slope ({name})"]
    return out
