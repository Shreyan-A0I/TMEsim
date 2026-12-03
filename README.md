# TMEsim

Model of melanoma killing by CD8 T cells (TILs), fit to Frangieh et al. 2021 (Perturb-CITE-seq, patient 2686).

## Setup

```bash
conda env create -f environment.yml
conda activate tmesim
```

## Layout

```
src/
  model.py            Model: viability ratio from TIL ratio, time and knockout
  data.py             data loaders
  fit_parameters/     fit scripts (r, kappa, s_g, p_m) -> results/params/*.json
results/params/       fitted values read by Model
notebooks/            baseline (M0/M1), evaluation, data exploration, M2 draft
viz/                  live 3D viewer
data/                 paper data (the 1 GB AnnData downloads on first use)
```

## Model

**Input:** TIL:tumor ratio `rho`, hours since TILs were added `t`, and `knockout`: a gene (`"B2M"`), a module (`"JAK/STAT"`, `"2"`, `"3"`, `"6"`, `"0"`) or none for a sensitive tumor.
**Output:** viability ratio T(t)/T0, tumor cells at time t over tumor cells at the start (y axis of Fig. 1b, 5b–d).

### 1. Command line

```bash
python -m src.model --rho 2 --t 48 --knockout B2M
```
```bash
python -m src.evaluation   # both models on held-out data -> results/evaluation/
```

### 2. Script (run from the repo root)

```python
from src.model import Model

model = Model()
model.viability(rho=2, t=48, knockout="B2M")   # 0.991
model.viability(rho=[1, 2, 4], t=48)           # arrays work
```

### 3. Notebook (in `notebooks/`)

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))

from src.model import Model
model = Model()
```

## Live viewer

```bash
python -m http.server 8765 -d viz   # open http://localhost:8765
```

Needs WebGL and internet (three.js loads from a CDN). Pick the TIL ratio, press **Release TILs**, click a cell for its protein close-up.
