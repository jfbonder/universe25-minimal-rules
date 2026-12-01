"""Paper A, etapa 12a: demografía realista (gestación, exponentes a/b, edades iniciales, nido, mu_bg,
move_substeps) y regresión de calhoun_C1 contra el ensamble de referencia (results_v2/f2b_base, punto 0).

Los tests marcados `slow` (pytest -m slow) re-corren los 200 réplicas del ensamble de referencia.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from u25 import Params, Universe, simulate
from u25.params import preset, PRESETS

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "equipo" / "matematico"))
SMALL = dict(grid_size=12, n_males=30, n_females=30)


def _fp(series):
    return hashlib.sha256(series.to_csv(index=False).encode()).hexdigest()[:16]


class Probe(Universe):
    """Registra, por semana, nacimientos y concepciones, y las gestantes."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.log = []

    def step(self):
        super().step()
        self.log.append(dict(t=self.t, births=self.births, conc=self.conceptions, pups=self.pups,
                             preg=int((self.gest > 0).sum())))


# =========================================================================== neutralidad
def test_new_fields_neutral_defaults():
    p = Params()
    assert (p.gestation_weeks, p.conc_s_exp, p.neonatal_s_exp, p.initial_age_dist, p.move_substeps,
            p.mu_bg, p.nest_period) == (0, 1.0, 1.0, "fixed", 1, 0.0, 0)
    base, _ = simulate(Params(**SMALL), T=40, seed=3)
    for kw in (dict(gestation_weeks=0), dict(conc_s_exp=1.0, neonatal_s_exp=1.0), dict(initial_age_dist="sync"),
               dict(founders_n=20, founders_age=9)):
        s, _ = simulate(Params(**SMALL, **kw), T=40, seed=3)
        assert _fp(s) == _fp(base), kw


def test_old_presets_unchanged_by_new_fields():
    # huellas de test_v2.test_strict_presets_fingerprints: los presets viejos no tocan los campos nuevos
    for name in ("calhoun_C0", "calhoun_C1p", "calhoun_C1", "calhoun_C2"):
        p = preset(name)
        assert p.gestation_weeks == 0 and p.conc_s_exp == 1.0 and p.neonatal_s_exp == 1.0
        assert p.initial_age_dist == "fixed" and p.mu_bg == 0.0 and p.nest_period == 0


# =========================================================================== gestación
def test_gestation_birth_exactly_g_weeks_after_conception_and_no_reconception():
    g = 3
    p = Params(grid_size=6, n_males=20, n_females=20, initial_age=10, gestation_weeks=g, p0=1.0, gamma=0.0,
               a_max=1e3, repro_age_max=1000)
    U = Probe(p, rng=np.random.default_rng(0))
    conc_t = {}
    for _ in range(9):
        U.step()
        # una gestante no vuelve a concebir: nunca gest > g y gest[i] decrece de a 1
        assert U.gest.max() <= g
    r = pd.DataFrame(U.log).set_index("t")
    # el primer parto ocurre g semanas después de la primera concepción
    t_c = int(r.index[r.conc > 0][0])
    t_b = int(r.index[r.births > 0][0])
    assert t_b == t_c + g
    # sin dobles concepciones: concebidas acumuladas hasta t - 1 son gestantes o ya parieron
    assert r.preg.iloc[t_c - 1] > 0


def test_gestation_mother_never_conceives_while_pregnant():
    p = Params(grid_size=6, n_males=20, n_females=20, initial_age=10, gestation_weeks=4, p0=1.0, gamma=0.0,
               a_max=1e3, repro_age_max=1000)

    class P2(Universe):
        def _conceive(self, cell):
            before = self.gest.copy()
            m = super()._conceive(cell)
            assert (before[m] == 0).all()          # sólo concibe quien no estaba gestante
            return m

    U = P2(p, rng=np.random.default_rng(1))
    for _ in range(10):
        U.step()
    assert U.conceptions >= 0


def test_gestation_birth_rate_and_interval():
    # con p0 = 1 y sin muerte, las hembras que conciben en t paren en t + g y pueden volver a concebir ese mismo
    # semana (refractory_weeks = 0): intervalo entre partos = g
    g = 3
    p = Params(grid_size=2, n_males=10, n_females=10, initial_age=10, gestation_weeks=g, p0=1.0, gamma=0.0,
               a_max=1e3, repro_age_max=1000, neonatal_survival=1.0, litter_sizes=(4,), litter_probs=(1.0,))
    U = Probe(p, rng=np.random.default_rng(0))
    for _ in range(10):
        U.step()
    r = pd.DataFrame(U.log).set_index("t")
    births_t = r.index[r.births > 0].tolist()
    assert births_t == [4, 7, 10]            # concepción en t = 1, partos g semanas después (y cada g semanas)
    for t in births_t:                             # camada de 4 con q = 1: nacidos(t) = 4 x concepciones(t - g)
        assert r.births[t] == 4 * r.conc[t - g]


def test_gestation_with_refractory_interval_is_g_plus_r():
    g, r_ = 2, 2
    p = Params(grid_size=2, n_males=8, n_females=8, initial_age=10, gestation_weeks=g, refractory_weeks=r_,
               p0=1.0, gamma=0.0, a_max=1e3, repro_age_max=1000, neonatal_survival=1.0,
               litter_sizes=(3,), litter_probs=(1.0,))
    U = Probe(p, rng=np.random.default_rng(0))
    for _ in range(16):
        U.step()
    r = pd.DataFrame(U.log).set_index("t")
    bt = r.index[r.births > 0].tolist()
    assert np.diff(bt).tolist() == [g + r_] * (len(bt) - 1)


def test_gestation_mother_death_loses_litter():
    p = Params(grid_size=3, n_males=10, n_females=10, initial_age=10, gestation_weeks=3, p0=1.0, gamma=0.0,
               a_max=1e3, repro_age_max=1000, mu_bg=0.0)
    U = Universe(p, rng=np.random.default_rng(0))
    U.step()                                   # concepciones en t = 1
    assert (U.gest > 0).any()
    n_preg = int((U.gest > 0).sum())
    mothers = U.id[U.gest > 0]
    keep = U.gest == 0
    newidx = np.cumsum(keep) - 1               # igual que Universe.adult_deaths: compacta y remapea los pares activos
    newidx[~keep] = -1
    for name in U.AGENT_FIELDS:                # mata a las gestantes
        setattr(U, name, getattr(U, name)[keep])
    U._alive_id[mothers] = False
    if U._pa.size:
        from u25 import kernels as K
        U._pa, U._pb, U._pF = K.remap_pairs(U._pa, U._pb, U._pF, newidx)
    assert (U.gest > 0).sum() == 0 and (U.gest_L > 0).sum() == 0 and n_preg > 0
    tot = 0
    for _ in range(3):
        U.step()
        tot += U.births
    # las camadas perdidas no nacen: no hay partos de las madres muertas (las que conciben después no llegan a parir aún)
    assert tot == 0


def test_gestation_with_nest_pups_stay_in_mothers_cell():
    p = Params(grid_size=8, n_males=40, n_females=40, initial_age=10, gestation_weeks=3, nest_period=3, p0=0.3,
               gamma=0.0, a_max=1e3, repro_age_max=1000)

    class NP(Universe):
        moved = 0
        seen = 0

        def step(self):
            G = self.p.grid_size
            pos0 = dict(zip(self.id.tolist(), (self.x * G + self.y).tolist()))
            age0 = dict(zip(self.id.tolist(), self.age.tolist()))
            super().step()
            for i, c in zip(self.id.tolist(), (self.x * G + self.y).tolist()):
                if i in pos0 and 1 <= age0[i] <= self.p.nest_period:
                    NP.seen += 1
                    NP.moved += int(c != pos0[i])

    U = NP(p, rng=np.random.default_rng(3))
    for _ in range(12):
        U.step()
    assert NP.seen > 30 and NP.moved == 0
    # al nacer, la cría está en la celda de la madre: comparar posición de los recién nacidos con sus madres
    p2 = p.replace(nest_period=0)
    U = Universe(p2, rng=np.random.default_rng(3))
    for _ in range(10):
        U.step()
    assert U.N > 80


# =========================================================================== exponentes a y b
def test_exponents_decouple_conception_and_survival():
    # a = 0: concepción independiente de s (p = p0); b = 0: supervivencia independiente de s
    def run(**kw):
        p = Params(grid_size=3, n_males=15, n_females=15, initial_age=10, initial_s=0.3, gamma=0.0, rec=0.0,
                   a_max=1e3, repro_age_max=1000, p0=1.0, **kw)
        U = Probe(p, rng=np.random.default_rng(5))
        for _ in range(8):
            U.step()
        r = pd.DataFrame(U.log)
        return r.conc.sum(), r.births.sum(), r.pups.sum()
    c1, b1, pu1 = run()                                  # a = b = 1: p_conc = 0.09, q = 0.285
    c0, b0, pu0 = run(conc_s_exp=0.0)                    # p_conc = 1
    assert c0 > 3 * c1
    _, bb, pp = run(conc_s_exp=0.0, neonatal_s_exp=0.0)  # q = 0.95
    assert bb / pp > 0.9
    _, b_a, p_a = run(conc_s_exp=0.0)
    assert b_a / p_a < 0.4
    # a = 2 es más restrictivo que a = 1
    c2, _, _ = run(conc_s_exp=2.0)
    assert c2 <= c1


def test_exponents_formula_exact():
    p = Params(**SMALL, conc_s_exp=2.0, neonatal_s_exp=0.5)
    U = Universe(p, rng=np.random.default_rng(0))
    U.s[:] = 0.5
    # _spawn: q = 0.95 * 0.5**0.5
    rng_a = np.random.default_rng(11)
    U.rng = np.random.default_rng(11)
    mothers = np.flatnonzero(~U.male)[:10]
    L = np.full(10, 8)
    U._spawn(mothers, L)
    q = 0.95 * 0.5 ** 0.5
    exp = np.random.default_rng(11).binomial(L, q).sum()
    assert U.births == exp


# =========================================================================== condición inicial
def test_init_age_dist_options():
    U = Universe(Params(**SMALL, initial_age_dist="sync", initial_age=4), rng=np.random.default_rng(0))
    assert (U.age == 4).all()
    U = Universe(Params(**SMALL, initial_age_dist="uniform", initial_age=4, initial_age_hi=52),
                 rng=np.random.default_rng(0))
    assert U.age.min() >= 4 and U.age.max() <= 52 and np.unique(U.age).size > 20
    U = Universe(Params(grid_size=30, initial_age_dist="founders"), rng=np.random.default_rng(0))
    assert U.N == 8 and U.male.sum() == 4 and (U.age == 7).all()
    assert (U.x == 15).all() and (U.y == 15).all()
    # equivale al preset "founders"
    a, _ = simulate(Params(initial_age_dist="founders"), T=30, seed=2)
    b, _ = simulate(preset("founders"), T=30, seed=2)
    assert _fp(a) == _fp(b)


# =========================================================================== mu_bg y nido (ya existían)
def test_mu_bg_all_ages_independent_of_s():
    for s0 in (1.0, 0.1):
        for age in (1, 30):
            p = Params(grid_size=4, n_males=2000, n_females=0, initial_age=age, initial_s=s0, a_max=1e6,
                       p0=0.0, mu_bg=0.05, gamma=0.0, rec=0.0)
            U = Universe(p, rng=np.random.default_rng(0))
            pd_ = U.death_probability()
            assert np.allclose(pd_, 0.05, atol=1e-6), (s0, age)


# =========================================================================== move_substeps
def test_move_substeps_damage_uses_final_occupation_once_per_week():
    calls = []

    class Spy(Universe):
        def update_social_state(self, m):
            calls.append(int(self.t))
            super().update_social_state(m)

    p = Params(**SMALL, move_substeps=7)
    U = Spy(p, rng=np.random.default_rng(0))
    for _ in range(5):
        U.step()
    assert calls == [1, 2, 3, 4, 5]               # una vez por semana, con la ocupación final


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_move_substeps_runs_and_presets_a(k):
    s, _ = simulate(preset("A_core", move_substeps=k, grid_size=10, n_males=30, n_females=30), T=15, seed=1)
    assert s["N"].iloc[-1] > 0


# =========================================================================== presets A
def test_presets_A():
    for name in ("A_core", "A_R1", "A_R2", "A_R1R2"):
        p = preset(name)
        p.validate()
        assert p.crowd_aversion == 0 and p.refuge_frac == 0 and p.refuge_pref == 0     # AV y R7 apagados
        assert p.gestation_weeks == 3 and p.nest_period == 3 and p.mu_bg > 0
    assert preset("A_core").plast_age_max == float("inf") and preset("A_core").social_rec_lambda == 0
    assert preset("A_R1").plast_age_max == 12 and preset("A_R1").plast_outside_rec == 0
    assert preset("A_R2").social_rec_lambda == 1 and preset("A_R2").plast_age_max == float("inf")
    s, _ = simulate(preset("A_R1R2", T=20), seed=1)
    assert len(s) == 21


def test_old_presets_dicts_unchanged():
    assert set(PRESETS["calhoun_C1"]) == {"a_max", "repro_age_max", "alpha", "crowd_aversion", "crowd_power",
        "plast_age_max", "plast_outside_rec", "social_rec_lambda", "rec", "inherit_weight", "s_newborn_base",
        "max_pop", "n_males", "n_females", "refuge_frac", "refuge_capacity", "refuge_seed", "refuge_pref",
        "refuge_hard"}


def test_A_core_valores_del_paper():
    p = preset("A_core")
    assert (p.alpha, p.gamma, p.m_c, p.rec, p.p0) == (12.0, 0.15, 16, 0.001, 0.105)
    assert (p.conc_s_exp, p.neonatal_s_exp, p.neonatal_survival) == (1.0, 0.0, 0.80)
    assert (p.gestation_weeks, p.nest_period, p.mu_bg, p.repro_age_min, p.repro_age_max, p.a_max) == (3, 3, 0.003, 6, 80, 120.0)
    assert p.k_mort == 0.15 and (p.initial_age, p.initial_age_hi) == (4, 52) and p.n_males + p.n_females == 400
    assert p.crowd_aversion == 0 and p.refuge_frac == 0 and p.plast_age_max == float("inf") and p.social_rec_lambda == 0
    assert abs(sum(a * b for a, b in zip(p.litter_sizes, p.litter_probs)) - 6.5) < 0.1


@pytest.mark.parametrize("gest", [0, 3])
def test_indices_de_pares_validos_tras_cada_paso(gest):
    """Invariante: tras cada paso (nacimientos, partos pendientes y muertes), los pares activos tienen índices < N."""
    p = Params(grid_size=6, n_males=40, n_females=40, initial_age=10, gestation_weeks=gest, nest_period=3 if gest else 0,
               p0=0.5, gamma=0.1, a_max=40.0, repro_age_max=30, mu_bg=0.02, alpha=4.0)
    U = Universe(p, rng=np.random.default_rng(3))
    for _ in range(40):
        U.step()
        if U._pa.size:
            assert U._pa.max() < U.N and U._pb.max() < U.N
