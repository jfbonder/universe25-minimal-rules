"""Genera las especificaciones de los ensambles de PRODUCCIÓN del paper A (docs/analysis_plan_A.md, §7).

Uso: python make_prod_specs_A.py   -> escribe specs/prod_A/*.json y specs/prod_A/morris_design.json
Determinista (no depende de nada aleatorio salvo el diseño de Morris, con semilla fija MORRIS_DESIGN_SEED).
Cada ensamble: preset A_core + "set" (overrides). Semillas por corrida: SeedSequence([base_seed, rep]).
"""
import json
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent / "specs" / "prod_A"
GROUP = "results_v3/prod_A"
T = 2000
CAP = 40000                      # max_pop para L = 30 (≈ 2,8 K_gamma); se escala con L^2
SEED = dict(confirm=25100, demog=25200, mobil=25300, sweep=25400, size=25500, found=25600, morris=25700)
MORRIS_DESIGN_SEED = 25799
N_TRAJ, LEVELS, REPS = 20, 4, 10


def ens(name, n, seed, **kw):
    kw = {"max_pop": CAP, **kw}
    return dict(name=name, preset="A_core", set=kw, n=n, base_seed=seed, T=T)


def spec(stage, ensembles):
    return dict(group=f"{GROUP}/{stage}", ensembles=ensembles)


specs = {}
s = SEED["confirm"]
specs["C_confirm"] = spec("confirm", [
    ens("ref", 200, s),
    ens("rm_damage", 200, s, gamma=0.0),
    ens("rm_stateconc", 200, s, conc_s_exp=0.0),
    ens("rm_longlife", 200, s, a_max=60.0, repro_age_max=50),
    ens("rm_alpha", 200, s, alpha=0.0),
    ens("null_randmove", 200, s, alpha=0.0, jump_prob=1.0, jump_mode="uniform"),
])
s = SEED["demog"]
specs["E1_demog"] = spec("demog", [
    ens("ref", 200, s),                              # mu_bg 0.003, gestación 3, edades U[4,52]
    ens("mu0", 200, s, mu_bg=0.0),
    ens("mu0.001", 200, s, mu_bg=0.001),
    ens("mu0.008", 200, s, mu_bg=0.008),
    ens("gest2", 200, s, gestation_weeks=2),
    ens("gest4", 200, s, gestation_weeks=4),
    ens("ic_sync", 200, s, initial_age_dist="sync", initial_age=4),
])
s = SEED["mobil"]
specs["E2_mobil"] = spec("mobil", [ens(f"ms{k}", 200, s, move_substeps=k) for k in (1, 2, 4, 7)])
s = SEED["sweep"]
specs["E3_alpha"] = spec("alpha", [ens(f"a{a:g}", 100, s, alpha=float(a))
                                   for a in (0, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24)])
specs["E4_rec"] = spec("rec", [ens(f"r{r:g}", 100, s, rec=float(r))      # r = 0,001 es el punto a12 de E3
                               for r in (0, 0.003, 0.01, 0.02, 0.05, 0.15)])
s = SEED["size"]
specs["E5_size"] = spec("size", [ens(f"L{L}", 60, s, grid_size=L, n_males=200 * L * L // 900,
                                     n_females=200 * L * L // 900, max_pop=CAP * L * L // 900)
                                 for L in (15, 30, 60)])
s = SEED["found"]
specs["E6_found"] = spec("founders", [ens("founders8", 100, s, initial_age_dist="founders",
                                          founders_n=8, founders_age=7)])

# ---------------------------------------------------------------- Morris (elementary effects), 8 factores
# x en {0, 1/3, 2/3, 1}; Delta = LEVELS / (2 (LEVELS - 1)) = 2/3. Mapas x -> valor del parámetro:
FACTORS = [
    ("alpha", lambda x: float(round(0.5 * (24 / 0.5) ** x, 4))),          # log-uniforme en [0,5; 24]
    ("gamma", lambda x: float(round(0.05 + x * (0.40 - 0.05), 4))),       # [0,05; 0,40]
    ("m_c", lambda x: int(round(10 + x * 10))),                           # {10, 13, 17, 20}
    ("rec", lambda x: float(round(x * 0.01, 5))),                         # [0; 0,01]
    ("p0", lambda x: float(round(0.085 + x * 0.04, 4))),                  # [0,085; 0,125]
    ("mu_bg", lambda x: float(round(x * 0.008, 5))),                      # [0; 0,008]
    ("gestation_weeks", lambda x: int(2 + round(2 * x))),                 # {2, 3, 3, 4}
    ("a_max", lambda x: float(round(100 + x * 40, 2))),                   # [100; 140]
]


def morris_design(r, k, p, rng):
    delta = p / (2 * (p - 1))
    grid = np.arange(p) / (p - 1)
    trajs = []
    for _ in range(r):
        x = rng.choice(grid[grid + delta <= 1 + 1e-12], size=k)          # base desde la que +Delta es posible
        sign = rng.choice([-1, 1], size=k)
        x = np.where(sign < 0, x + delta, x)                               # si baja, arranca arriba
        order = rng.permutation(k)
        pts = [x.copy()]
        for j in order:
            x = x.copy()
            x[j] = x[j] + sign[j] * delta
            pts.append(x)
        trajs.append(dict(order=order.tolist(), points=[np.round(q, 6).tolist() for q in pts]))
    return trajs


traj = morris_design(N_TRAJ, len(FACTORS), LEVELS, np.random.default_rng(MORRIS_DESIGN_SEED))
mens = []
for it, tr in enumerate(traj):
    for ip, x in enumerate(tr["points"]):
        kw = {name: f(v) for (name, f), v in zip(FACTORS, x)}
        mens.append(ens(f"t{it:02d}p{ip}", REPS, SEED["morris"], **kw))
specs["E7_morris"] = spec("morris", mens)

OUT.mkdir(parents=True, exist_ok=True)
for k, v in specs.items():
    json.dump(v, open(OUT / f"{k}.json", "w"), indent=1)
json.dump(dict(factors=[f for f, _ in FACTORS], levels=LEVELS, delta=LEVELS / (2 * (LEVELS - 1)),
               n_traj=N_TRAJ, reps=REPS, design_seed=MORRIS_DESIGN_SEED, trajectories=traj),
          open(OUT / "morris_design.json", "w"), indent=1)
tot = sum(e["n"] for v in specs.values() for e in v["ensembles"])
print({k: len(v["ensembles"]) for k, v in specs.items()}, "corridas:", tot)
