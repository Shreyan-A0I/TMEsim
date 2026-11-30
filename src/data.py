# Loaders for the Frangieh et al. 2021 data. All paths resolve from the repo root,
# so scripts and notebooks work from any working directory.
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SCP = DATA / "scp"
SUPP_TABLES = DATA / "paper" / "frangieh_2021_supp_tables.xlsx"

CONTROL_TARGETS = {"NO_SITE", "ONE_NON-GENE_SITE"}  # non-targeting guide families


def guide_target(sgrna: str) -> str:
    # "CD274_2" -> "CD274". pertpy's perturbation_name column strips digits, so derive from the guide.
    return re.sub(r"_\d+$", "", sgrna)


def load_adata():
    # pertpy processed AnnData: 126,966 single-guide cells x 23,712 genes, X = ln(1+CPM).
    # Downloaded once (~1 GB) to data/frangieh_2021.h5ad.
    import pertpy as pt
    import scanpy as sc

    sc.settings.datasetdir = DATA
    return pt.data.frangieh_2021()


def load_metadata() -> pd.DataFrame:
    # SCP RNA_metadata.csv: one row per cell (218,331), indexed by cell name.
    # Columns: condition, MOI (guides per cell), sgRNA (empty unless MOI == 1), UMI_count.
    # Row 2 of the file is an SCP type annotation ("TYPE,group,..."), not a cell.
    return pd.read_csv(SCP / "RNA_metadata.csv", skiprows=[1], index_col="NAME")


def load_supp_table(sheet: str) -> pd.DataFrame:
    # One sheet of the paper's supplementary workbook, e.g. "2j".
    # Each sheet starts with title rows; the header row is the first whose first cell is a column name.
    raw = pd.read_excel(SUPP_TABLES, sheet_name=f"Supplementary Table {sheet}", header=None)
    header = raw.index[raw[0].isin(["id", "sgrna", "Guide Name"])][0]
    df = raw.iloc[header + 1 :].reset_index(drop=True)
    df.columns = raw.iloc[header]
    return df.dropna(axis=1, how="all").infer_objects()


def load_screen(stat: str = "lfc") -> pd.DataFrame:
    # Viability screen per gene, co-culture vs IFNγ arm at 48 h (MAGeCK, Supp. Table 2g/2k/2o).
    # stat: "lfc" = log2 fold change (MAGeCK reports the same LFC under neg| and pos|);
    #       "fdr" = FDR for enrichment in co-culture (pos|), i.e. for resistance.
    # Returns genes (248) x TIL:tumor ratio (columns 1, 2, 4).
    column = {"lfc": "neg|lfc", "fdr": "pos|fdr"}[stat]
    sheets = {1: "2g", 2: "2k", 4: "2o"}
    return pd.DataFrame({rho: load_supp_table(s).set_index("id")[column].astype(float) for rho, s in sheets.items()})


def load_modules() -> pd.Series:
    # Target modules of Fig. 4c,d (Supp. Table 6, guide clusters 0-7): knockouts grouped by a similar effect
    # on RNA/protein expression in co-culture. IFN-γ-JAK/STAT knockouts were left out of this clustering.
    # Returns knockout gene (165) -> module number.
    raw = pd.read_excel(SUPP_TABLES, sheet_name="Supplementary Table 6", header=None).iloc[4:, :2].dropna()
    return pd.Series(raw[0].astype(int).values, index=raw[1].values, name="module")


def load_screen_guides() -> pd.DataFrame:
    # Viability screen per guide (1,501): log2 fold change, co-culture vs IFNγ arm at 48 h (Supp. Table 2h/2l/2p).
    # Returns guides x [gene, LFC at TIL:tumor ratio 1, 2, 4]. Gene-level LFC (load_screen) = median of the gene's guides.
    sheets = {1: "2h", 2: "2l", 4: "2p"}
    tables = {rho: load_supp_table(s).set_index("sgrna") for rho, s in sheets.items()}
    out = pd.DataFrame({rho: t["LFC"].astype(float) for rho, t in tables.items()})
    out.insert(0, "gene", tables[1]["Gene"])
    return out


def load_cell_counts() -> pd.DataFrame:
    # Perturb-CITE-seq cells with exactly one guide (MOI = 1), counted per target gene x condition.
    # Rows: 248 genes + 2 control families (CONTROL_TARGETS); columns: Control, IFNγ, Co-culture.
    meta = load_metadata()
    meta = meta[meta["MOI"] == 1]
    return meta.groupby([meta["sgRNA"].map(guide_target), "condition"]).size().unstack(fill_value=0)


def load_csv(path: str) -> pd.DataFrame:
    # Small tables under data/, e.g. "digitized/fig1b.csv" or "paper/killing_48h.csv"; "#" lines are source notes.
    return pd.read_csv(DATA / path, comment="#")
