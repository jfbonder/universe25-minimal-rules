"""Barrido EXPLORATORIO de tamaño de grilla (no registrado). L = 10..120, n = 200, semillas 27000 + L.
Lee results_v3/explor_size/L*/, evalúa con u25.objectives_A y escribe results_v3/explor_size/size_summary.json."""
import json, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12b_runner as R  # noqa
from u25.params import Params  # noqa
import u25.objectives_A as OA  # noqa

base = R.REPO / "results_v3/explor_size"
out = {}
for d in sorted(base.glob("L*/meta.json"), key=lambda p: int(p.parent.name[1:])):
    d = d.parent; L = int(d.name[1:]); K = 16 * L * L
    runs, meta = R.load_ensemble(d); p = Params.from_dict(meta["params"])
    runs = [(pd.DataFrame(S), sm) for S, sm in runs]
    _, ag = OA.evaluate_ensemble_A(runs, p)
    sm = [s for _, s in runs]
    te = np.array([s["t_ext"] for s in sm], float); tp = np.array([s["t_peak"] for s in sm], float)
    tb = np.array([s["t_B0"] if s.get("t_B0") is not None else np.nan for s in sm], float)
    nm = np.array([s["N_max"] for s in sm], float)
    out[L] = dict(n=len(sm), K=K, P_ext=ag["P_ext"], joint=bool(ag["joint"]),
                  rates={c: round(ag["criteria"][c]["rate"], 3) for c in OA.ESSENTIAL_A + OA.ANTI_A},
                  wilson_lo={c: round(ag["criteria"][c]["wilson_lo"], 3) for c in OA.ESSENTIAL_A + OA.ANTI_A},
                  Npk_over_K=np.quantile(nm / K, [.1, .5, .9]).round(3).tolist(),
                  t_pk=np.quantile(tp, [.1, .5, .9]).tolist(), t_ext=np.quantile(te, [.1, .5, .9]).tolist(),
                  t_B0=np.nanquantile(tb, [.1, .5, .9]).tolist(), text_minus_tB0=float(np.nanmedian(te - tb)))
Ls = np.array(sorted(out)); x = np.log(Ls.astype(float) ** 2)
for key in ("t_ext", "t_B0"):
    y = np.array([out[L][key][1] for L in Ls]); b, a = np.polyfit(x, y, 1)
    out[f"fit_{key}_vs_lnL2"] = dict(intercept=a, slope=b, resid_max=float(np.max(np.abs(y - (a + b * x)))))
json.dump(out, open(base / "size_summary.json", "w"), indent=1, default=float)
for L in Ls:
    o = out[L]
    print(L, o["Npk_over_K"][1], o["t_pk"][1], o["t_B0"][1], o["t_ext"][1], o["joint"], o["rates"]["O5"], o["rates"]["A2"], o["P_ext"])
print({k: v for k, v in out.items() if str(k).startswith("fit")})
