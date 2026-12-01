"""Escalas de movilidad (D_eff, t_mix, t_det, t_mix/t_det) del barrido de alpha de la producción del paper A
(results_v3/prod_A/alpha/a*), con el mismo método que prod_A_mobility.py (réplicas 0-9 re-simuladas 21 semanas con
las semillas del ensamble; t_det de las corridas guardadas). Exploratorio. Salida:
results/fisico_estadistico_figsA/alpha_scales.json (no escribe en results_v3)."""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a12b_runner import load_ensemble, REPO  # noqa: E402
from u25.params import Params  # noqa: E402
from u25.model import Universe  # noqa: E402

G = REPO / "results_v3/prod_A/alpha"
OUTF = REPO / "results/fisico_estadistico_figsA/alpha_scales.json"
out = {}
for k in ["0", "0.25", "0.5", "1", "2", "4", "6", "8", "12", "16", "24"]:
    d = G / f"a{k}"
    meta = json.load(open(d / "meta.json"))
    p = Params.from_dict(meta["params"])
    D = []
    for rep in range(10):
        U = Universe(p, rng=np.random.default_rng(np.random.SeedSequence([meta["base_seed"], rep])))
        prev, acc = {}, []

        def cb(U):
            if U.t > 20:
                return
            nest = U.age <= p.nest_period
            cur = {int(i): (int(x), int(y)) for i, x, y, n in zip(U.id, U.x, U.y, nest) if not n}
            for i, (x, y) in cur.items():
                if i in prev:
                    acc.append((x - prev[i][0]) ** 2 + (y - prev[i][1]) ** 2)
            prev.clear(); prev.update(cur)
        U.run(21, callback=cb)
        D.append(np.mean(acc) / 4.0)
    runs, _ = load_ensemble(d)
    ton, thalf = [], []
    for S, _ in runs:
        t = S["t"]
        a = np.flatnonzero(S["f_over"] >= 0.05)
        b = np.flatnonzero(np.nan_to_num(S["S_adult"], nan=1) < 0.5)
        if a.size and b.size:
            ton.append(t[a[0]]); thalf.append(t[b[0]])
    Dm = float(np.mean(D)); tmix = p.grid_size ** 2 / (4 * Dm)
    tdet = float(np.median(np.array(thalf) - np.array(ton)))
    out[k] = dict(D_eff=Dm, D_eff_sd=float(np.std(D, ddof=1)), t_mix=tmix, t_det=tdet,
                         ratio=tmix / tdet if tdet > 0 else float("nan"), n_Deff=10, n_tdet=len(ton))
    print(k, out[k], flush=True)
json.dump(out, open(OUTF, "w"), indent=1)
