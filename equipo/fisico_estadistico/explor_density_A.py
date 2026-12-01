"""Barrido EXPLORATORIO de densidad inicial (no registrado). L = 30, N0 = 8..1800, n = 100, semillas 28000+i.
Lee results_v3/explor_density/L*/, evalúa con u25.objectives_A y escribe results_v3/explor_size/density_summary.json."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12b_runner as R  # noqa
from u25.params import Params  # noqa
import u25.objectives_A as OA  # noqa

base = R.REPO / "results_v3/explor_density"
out = {}
for d in sorted(base.glob("N*/meta.json"), key=lambda p: int(p.parent.name[1:])):
    d = d.parent; L = int(d.name[1:]); K = 16 * 30 * 30  # L aquí es N0
    runs, meta = R.load_ensemble(d); p = Params.from_dict(meta["params"])
    runs = [(pd.DataFrame(S), sm) for S, sm in runs]
    _, ag = OA.evaluate_ensemble_A(runs, p)
    sm = [s for _, s in runs]
    te = np.array([s["t_ext"] for s in sm], float); tp = np.array([s["t_peak"] for s in sm], float)
    tb = np.array([s["t_B0"] if s.get("t_B0") is not None else np.nan for s in sm], float)
    nm = np.array([s["N_max"] for s in sm], float)
    nmax_abs = np.quantile(nm, [.1, .5, .9]).tolist()
    out[L] = dict(n=len(sm), K=K, P_ext=ag["P_ext"], joint=bool(ag["joint"]),
                  rates={c: round(ag["criteria"][c]["rate"], 3) for c in OA.ESSENTIAL_A + OA.ANTI_A},
                  wilson_lo={c: round(ag["criteria"][c]["wilson_lo"], 3) for c in OA.ESSENTIAL_A + OA.ANTI_A},
                  N_max=nmax_abs, Npk_over_K=np.quantile(nm / K, [.1, .5, .9]).round(3).tolist(),
                  t_pk=np.quantile(tp, [.1, .5, .9]).tolist(), t_ext=np.quantile(te, [.1, .5, .9]).tolist(),
                  t_B0=np.nanquantile(tb, [.1, .5, .9]).tolist(), text_minus_tB0=float(np.nanmedian(te - tb)))
Ls = np.array(sorted(out))
json.dump(out, open(base / "density_summary.json", "w"), indent=1, default=float)
for L in Ls:
    o = out[L]
    print(L, o["N_max"][1], o["Npk_over_K"][1], o["t_pk"][1], o["t_B0"][1], o["t_ext"][1], o["joint"], o["rates"]["O5"], o["rates"]["A2"], o["P_ext"])

