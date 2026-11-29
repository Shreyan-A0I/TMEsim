# Loaders for the Frangieh et al. 2021 data. All paths resolve from the repo root,
# so scripts and notebooks work from any working directory.
import re
from datetime import datetime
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


def load_screen_lfc() -> pd.DataFrame:
    # Viability screen, per gene: log2 fold change of co-culture vs IFNγ arm at 48 h (MAGeCK, Supp. Table 2g/2k/2o).
    # MAGeCK reports the same LFC under neg| and pos|.
    # Returns genes (248) x TIL:tumor ratio (columns 1, 2, 4).
    sheets = {1: "2g", 2: "2k", 4: "2o"}
    cols = {rho: load_supp_table(s).set_index("id")["neg|lfc"].astype(float) for rho, s in sheets.items()}
    return pd.DataFrame(cols)


def load_regulatory_matrix(condition: str = "cocx") -> pd.DataFrame:
    # Perturb-CITE-seq regulatory effects (beta): RNA/protein features x knockout genes.
    # condition: "cocx" (co-culture), "treated" (IFNγ) or "untreated".
    # Columns also hold covariates (G1, S, G2M, UMI, MOI0) and control guides, not only gene knockouts.
    return pd.read_csv(SCP / f"{condition}_regulatory_matrix.csv", index_col=0)


def load_programs() -> pd.Series:
    # Co-regulated programs of Fig. 4c,d (Supp. Table 6, feature clusters 0-3 = programs A-D).
    # Returns feature name -> program letter.
    # Excel stored one gene name as a date (SEPT10 -> 2020-09-10); restore it.
    raw = pd.read_excel(SUPP_TABLES, sheet_name="Supplementary Table 6", header=None).iloc[4:, 2:4].dropna()
    names = raw[3].map(lambda v: f"SEPT{v.day}" if isinstance(v, datetime) else v)
    return pd.Series(raw[2].astype(int).map(dict(enumerate("ABCD"))).values, index=names.values, name="program")
