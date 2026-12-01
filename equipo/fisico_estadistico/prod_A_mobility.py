"""Escalas de movilidad de la producción del paper A (exploratorio, analysis_plan_A §6): para cada ensamble de
results_v3/prod_A/mobil/ms{1,2,4,7}: D_eff = <|dr|^2>/4 por semana (no-crías, semanas 1-20, mismos id; réplicas
0-9 re-simuladas con las semillas del ensamble), t_mix = L^2/(4 D_eff), t_det = t_ad½ - t_on (t_on: f_over >= 0.05;
t_ad½: S_adult < 0.5; medianas sobre el ensamble) y t_mix/t_det. Salida: results_v3/prod_A/mobil/scales.json.
"""
import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from a12b_runner import load_ensemble, REPO  # noqa: E402
from u25.params import Params  # noqa: E402
from u25.model import Universe  # noqa: E402

G = REPO / "results_v3/prod_A/mobil"
out = {}
for k in [1, 2, 4, 7]:
    d = G / f"ms{k}"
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
    out[f"ms{k}"] = dict(D_eff=Dm, D_eff_sd=float(np.std(D, ddof=1)), t_mix=tmix, t_det=tdet,
                         ratio=tmix / tdet if tdet > 0 else float("nan"), n_Deff=10, n_tdet=len(ton))
    print(k, out[f"ms{k}"], flush=True)
json.dump(out, open(G / "scales.json", "w"), indent=1)
