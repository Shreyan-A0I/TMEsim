# The models being compared, and the two quantities every test asks of them.
#
# Every test calls the model files themselves (src/model.py, src/model_w_saturation.py) through two functions:
#   ln_survival(model, rho, t)            ln f: tumor with TILs / tumor without TILs at the same time (growth cancels)
#   ln_enrichment(model, gene, rho, t)    ln e: how much a knockout's share of the tumor grows under TILs
# Both come from model.viability(), so a test scores exactly what the model file predicts.
import numpy as np

from src.model import Model as OriginalModel
from src.model_w_saturation import Model as SaturationModel

# name -> (model class, what each model was fit on; used to label every result as in-sample or out-of-sample)
MODELS = {
    "Original": (OriginalModel, {"killing": "ED Fig. 3a", "knockouts": "viability screen"}),
    "Saturation + exhaustion": (SaturationModel, {"killing": "Fig. 1b (+ potency on ED Fig. 3a)",
                                                  "knockouts": "viability screen, essential genes set to 0"}),
}


def load_models():
    # name -> instance, reading the parameters currently in results/params
    return {name: cls() for name, (cls, _) in MODELS.items()}


def _viability(model, rho, t, knockout=None, potency=None):
    # potency only exists in the saturation model; None = each model's own default (Fig. 1b strength for it)
    if potency is None:
        return model.viability(rho, t, knockout)
    return model.viability(rho, t, knockout, potency=potency)


def ln_survival(model, rho, t, potency=None):
    # ln f = ln(T/T0 with TILs) - ln(T/T0 without TILs). The no-TIL term is the model's own growth, so r cancels.
    return np.log(_viability(model, rho, t, None, potency)) - np.log(_viability(model, 0.0, t, None, potency))


def ln_enrichment(model, gene, rho, t, potency=None):
    # ln e = ln(knockout cells / normal cells), relative to no TILs. Growth is the same for both, so it cancels.
    return np.log(_viability(model, rho, t, gene, potency)) - np.log(_viability(model, rho, t, None, potency))
