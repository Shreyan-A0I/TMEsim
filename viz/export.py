# Data for the live viewer (viz/index.html). Run from the repo root: python -m viz.export
# Writes viz/data/tmesim.json:
#   params  r, kappa (h^-1) and p per module, taken by running notebooks/TMEsim_baseline.ipynb (the model's home)
#   classes sensitive (non-targeting guides) + one class per M1 module, with its resistant knockouts
#   cells   real Perturb-CITE-seq cells (name, guide) from the IFNγ arm (= tumor cells before TILs), up to CELLS_PER_CLASS per class,
#           each with a few RNA/protein levels relative to the mean of non-targeting cells
import json
import os
from pathlib import Path

import anndata
import matplotlib
import numpy as np
import pandas as pd

from src.data import CONTROL_TARGETS, DATA, ROOT, guide_target

NOTEBOOK = ROOT / "notebooks" / "TMEsim_baseline.ipynb"
OUT = ROOT / "viz" / "data" / "tmesim.json"
CELLS_PER_CLASS = 300

# Modules of M1 as named in the notebook: class id -> (label, notebook suffix of ko_* and p_*)
MODULES = {"JAKSTAT": ("IFNγ–JAK/STAT", "JAKSTAT"), "M2": ("Module 2", "2"), "M3": ("Module 3", "3"), "M6": ("Module 6", "6")}

# Shown per cell. kind "protein" = CITE-seq antibody (obsm protein_expression), "rna" = gene (X); both ln(1+x).
# "ifn" = mean of STAT1 and IRF1 RNA, the IFNγ-response genes the JAK/STAT knockouts lose.
FEATURES = [
    ("mhc", "Surface MHC-I (HLA_A antibody)", "protein", ["HLA_A protein"]),
    ("cd58", "Surface CD58", "protein", ["CD58 protein"]),
    ("pdl1", "Surface PD-L1", "protein", ["CD274 protein"]),
    ("b2m", "B2M RNA", "rna", ["B2M"]),
    ("hlaa", "HLA-A RNA", "rna", ["HLA-A"]),
    ("ifn", "IFNγ response (STAT1, IRF1 RNA)", "rna", ["STAT1", "IRF1"]),
]


def run_notebook(path: Path) -> dict:
    # Executes the notebook's code cells in order (cwd = its folder, no plots) and returns its variables,
    # so every fitted number here is the notebook's, not a copy.
    matplotlib.use("Agg")
    cells = json.loads(path.read_text())["cells"]
    namespace, cwd = {}, os.getcwd()
    os.chdir(path.parent)
    try:
        for cell in cells:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), namespace)
    finally:
        os.chdir(cwd)
    return namespace


def feature_matrix(adata, rows: np.ndarray) -> np.ndarray:
    # rows: sorted cell indices. Returns (len(rows), len(FEATURES)) levels on the linear scale, expm1(ln(1+x)).
    proteins = list(adata.uns["protein_names"])
    genes = sorted({g for *_, kind, names in FEATURES if kind == "rna" for g in names})
    X = adata.X[rows][:, [adata.var_names.get_loc(g) for g in genes]]
    rna = pd.DataFrame(np.expm1(np.asarray(X.todense() if hasattr(X, "todense") else X)), columns=genes)
    prot = pd.DataFrame(np.expm1(adata.obsm["protein_expression"][rows].astype(float)), columns=proteins)
    cols = [(prot if kind == "protein" else rna)[names].mean(axis=1) for *_, kind, names in FEATURES]
    return np.column_stack(cols)


def main():
    nb = run_notebook(NOTEBOOK)
    # Backed (read on demand) instead of load_adata(), which reads all ~1 GB; the file is fetched by load_adata() once
    adata = anndata.read_h5ad(DATA / "frangieh_2021.h5ad", backed="r")
    ifn = (adata.obs["condition"] == "IFNγ").values
    target = adata.obs["sgRNA"].astype(str).map(guide_target).values

    classes = [{"id": "S", "label": "Non-targeting (sensitive)", "p": 0.0, "knockouts": sorted(CONTROL_TARGETS)}]
    for cid, (label, suffix) in MODULES.items():
        classes.append({"id": cid, "label": label, "p": float(nb[f"p_{suffix}"]), "knockouts": list(nb[f"ko_{suffix}"])})

    rng = np.random.default_rng(0)
    rows, labels = [], []
    for c in classes:
        pool = np.where(ifn & np.isin(target, c["knockouts"]))[0]
        c["n_available"] = int(len(pool))
        pick = np.sort(rng.choice(pool, size=min(CELLS_PER_CLASS, len(pool)), replace=False))
        rows.append(pick)
        labels += [c["id"]] * len(pick)
    rows = np.concatenate(rows)
    order = np.argsort(rows)  # backed AnnData reads need increasing indices
    levels = np.empty((len(rows), len(FEATURES)))
    levels[order] = feature_matrix(adata, rows[order])

    # Relative to the mean of the sampled non-targeting cells: 1 = typical sensitive cell
    labels = np.array(labels)
    levels /= levels[labels == "S"].mean(axis=0)
    for c in classes:
        c["mean_level"] = dict(zip([f[0] for f in FEATURES], np.round(levels[labels == c["id"]].mean(axis=0), 3).tolist()))
        print(f"{c['id']:8s} p={c['p']:+.2f} n={int((labels == c['id']).sum())}/{c['n_available']}  {c['mean_level']}")

    out = {
        "source": "Frangieh et al. 2021; params from notebooks/TMEsim_baseline.ipynb; cells = IFNγ arm, MOI 1 (pertpy AnnData)",
        "params": {"r": float(nb["r"]), "kappa": float(nb["kappa"]), "t_screen": float(nb["t_screen"]), "fdr_cut": float(nb["FDR_CUT"])},
        "features": [{"key": k, "label": label, "kind": kind} for k, label, kind, _ in FEATURES],
        "classes": classes,
        "cells": {
            "class": labels.tolist(),
            "guide": adata.obs["sgRNA"].astype(str).values[rows].tolist(),
            "name": adata.obs_names.values[rows].tolist(),
            "levels": np.round(levels, 3).tolist(),
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e3:.0f} kB): r={out['params']['r']:.4f}, kappa={out['params']['kappa']:.4f}")


if __name__ == "__main__":
    main()
