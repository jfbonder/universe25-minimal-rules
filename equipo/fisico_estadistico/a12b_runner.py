"""Runner reanudable del paper A, etapa 12b (físico estadístico).

Uso:  python a12b_runner.py SPEC.json [--jobs 4]
SPEC.json: {"group": "results_v3/<subdir>", "ensembles": [{"name":..., "preset":"A_core", "set":{...},
            "n":120, "base_seed":..., "T":800}, ...]}
Cada réplica r de un ensamble usa la semilla SeedSequence([base_seed, r]) (números aleatorios comunes entre
ensambles con el mismo base_seed). Cada corrida se guarda apenas termina en <group>/<name>/runs/r####.npz
(serie, columnas SERIES; resumen JSON). Al relanzar se saltean las corridas hechas. Log: <group>/<name>/progress.log.
Correcciones fijas sobre el preset (parámetros aprobados por el autor que faltan en u25.params): FIX.
"""
from __future__ import annotations
import json, os, sys, time, traceback
from pathlib import Path
import multiprocessing as mp
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from u25.params import preset, Params  # noqa: E402
from u25.model import Universe        # noqa: E402

# neonatal_survival = 0.80 (aprobado por el autor) falta en el preset A_core de u25 (queda en 0.95).
FIX = dict(neonatal_survival=0.80)
SERIES = ["t", "N", "N_m", "N_f", "births", "deaths", "conceptions", "pups", "deaths_social_exp", "S_mean",
          "S_adult", "s_q10", "s_q50", "s_q90", "N_repro_f", "N_repro_m", "S_repro_f", "mean_age", "age_min",
          "occ_max", "occ_frac_cells", "mstar", "f_over", "N_adult", "n_mat", "s_mat", "low_s_frac",
          "coh_f_born", "coh_f_ever_conceived", "n_aw", "s_aw"]


def make_params(ens: dict) -> Params:
    kw = dict(FIX)
    kw.update(ens.get("set", {}))
    kw["T"] = int(ens.get("T", 800))
    return preset(ens.get("preset", "A_core"), **kw)


def _work(task):
    pdict, rep, base_seed, fn = task
    t0 = time.perf_counter()
    try:
        p = Params.from_dict(pdict)
        U = Universe(p, rng=np.random.default_rng(np.random.SeedSequence([int(base_seed), int(rep)])))
        S, summ = U.run(p.T)
        cols = [c for c in SERIES if c in S.columns]
        arr = {c: S[c].to_numpy(np.float64) for c in cols}
        summ = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in summ.items()
                if isinstance(v, (int, float, bool, str, np.floating, np.integer)) or v is None}
        summ.update(rep=int(rep), base_seed=int(base_seed), wall=time.perf_counter() - t0)
        tmp = str(fn) + f".tmp{os.getpid()}.npz"
        np.savez_compressed(tmp, summary=json.dumps(summ), **arr)
        os.replace(tmp, fn)
        return ("ok", rep, None)
    except Exception:
        return ("err", rep, traceback.format_exc())


def run_ensemble(group: Path, ens: dict, jobs: int):
    d = group / ens["name"]
    (d / "runs").mkdir(parents=True, exist_ok=True)
    p = make_params(ens)
    meta = dict(ens, params=json.loads(p.to_json()), fix=FIX, seed_rule="SeedSequence([base_seed, rep])")
    mf = d / "meta.json"
    if mf.exists():
        old = json.load(open(mf))
        if old["params"] != meta["params"] or old["base_seed"] != meta["base_seed"]:
            raise RuntimeError(f"{d}: meta incompatible con la existente")
    json.dump(meta, open(mf, "w"), indent=1)
    todo = [r for r in range(int(ens["n"])) if not (d / "runs" / f"r{r:04d}.npz").exists()]
    log = open(d / "progress.log", "a")
    log.write(f"{time.strftime('%F %T')} start {ens['name']} todo={len(todo)}/{ens['n']}\n"); log.flush()
    if todo:
        pd_ = json.loads(p.to_json())
        tasks = [(pd_, r, ens["base_seed"], d / "runs" / f"r{r:04d}.npz") for r in todo]
        with mp.get_context("fork").Pool(jobs) as pool:
            for k, (st, r, err) in enumerate(pool.imap_unordered(_work, tasks), 1):
                if st == "err":
                    log.write(f"ERR rep {r}\n{err}\n")
                if k % 20 == 0 or k == len(tasks):
                    log.write(f"{time.strftime('%F %T')} {k}/{len(tasks)}\n")
                log.flush()
    log.write(f"{time.strftime('%F %T')} done {ens['name']}\n"); log.close()


def load_ensemble(d):
    d = Path(d)
    out = []
    for fn in sorted((d / "runs").glob("r*.npz")):
        z = np.load(fn)
        S = {k: z[k] for k in z.files if k != "summary"}
        out.append((S, json.loads(str(z["summary"]))))
    return out, json.load(open(d / "meta.json"))


if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    group = REPO / spec["group"]
    group.mkdir(parents=True, exist_ok=True)
    for ens in spec["ensembles"]:
        run_ensemble(group, ens, jobs)
    print("ALL DONE", sys.argv[1], flush=True)
