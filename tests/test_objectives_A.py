"""Evaluador único del paper A (u25/objectives_A.py): casos sintéticos que pasan y fallan cada criterio,
agregado de ensamble, aislamiento de O8b y prueba (slow) sobre results_v2/f2b_base (sólo funcionamiento)."""
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from u25 import objectives_A as oa
from u25.params import Params, preset

ROOT = Path(__file__).resolve().parents[1]
P = preset("calhoun_C1")            # K = 8 * 30^2 = 7200
K = P.grid_size ** 2 * P.m_c
T = 400


def synth(npk=0.4, t_pk=50, t_ext=200, t_birth_end=53, f_occ=0.6, floor=0.0, rebound=0.0, birth_tail=0,
          birth_stop_early=None, young=False, social=False):
    """Serie sintética tipo Calhoun: crecimiento logístico hasta t_pk, declive lento hasta t_ext."""
    t = np.arange(T + 1, dtype=float)
    Nk = npk * K
    up = 400 + (Nk - 400) / (1 + np.exp(-(t - 15) / 6))
    up = up * (t <= t_pk) + 0
    down = Nk * np.clip(1 - (t - t_pk) / (t_ext - t_pk), 0, 1)
    N = np.where(t <= t_pk, up, down)
    if rebound:
        bump = rebound * Nk * np.exp(-0.5 * ((t - (t_pk + 0.6 * (t_ext - t_pk))) / 8) ** 2)
        N = N + bump * (t > t_pk)
    N = np.round(N + floor)
    if t_ext < T and not floor:
        N[t >= t_ext] = 0
    end = birth_stop_early or t_birth_end
    if birth_stop_early:      # natalidad plena hasta esa semana y corte abrupto (la per cápita cae recién entonces)
        end = birth_stop_early
        g = (t <= end) * 1.0
    else:                     # natalidad per cápita decreciente desde la semana 35, nula en t_birth_end
        g = np.clip((end - t) / (end - 35), 0, 1)
    births = 0.05 * N * g
    if birth_tail:
        births = births + np.where((t > end) & (t <= end + birth_tail), 0.03 * N, 0.0)
    if rebound:
        births = births + np.where(t > t_pk + 0.4 * (t_ext - t_pk), 0.05 * N, 0.0)
    births = np.round(births)
    S = pd.DataFrame(dict(
        t=t, N=N, births=births, conceptions=births, occ_frac_cells=np.full(t.size, f_occ),
        N_repro_f=N / 2, N_f=0.6 * N, deaths=np.full(t.size, 10.0),
        deaths_social_exp=np.full(t.size, 10.0 if social else 0.0),
        age_min=np.full(t.size, 4.0) if young else np.maximum(t - end, 4.0)))
    S.loc[S.N == 0, "N_f"] = 0
    return S


def run(S, p=P, summ=None):
    return oa.evaluate_run_A(S, p, summ)


def st(res, k):
    return res[k].status


# ---------------------------------------------------------------- caso base
def test_good_run_passes_everything():
    r = run(synth())
    for k in oa.ESSENTIAL_A + oa.DESIRABLE_A:
        assert st(r, k) == oa.PASS, (k, r[k])
    for k in oa.ANTI_A:
        assert st(r, k) == oa.CLEAR, (k, r[k])
    assert st(r, "run_status") == "pass"


def test_t_pk_is_smoothed_argmax_single_definition():
    S = synth()
    S.loc[20, "N"] += 0.8 * S.N.max()              # un pico espurio aislado: argmax crudo = 20, suavizado no
    assert int(np.argmax(S.N)) == 20
    ct = oa.characteristic_times_A(S, P)
    assert abs(ct["t_pk"] - 50) <= 10
    assert "t_pk_prime" not in ct and "t_plateau_start" not in ct
    assert ct["N_pk"] == S.N.max()


def test_t_B99_definition():
    S = synth()
    ct = oa.characteristic_times_A(S, P)
    cb = np.cumsum(S.births.to_numpy())
    assert cb[int(ct["t_B99"])] >= 0.99 * cb[-1] and cb[int(ct["t_B99"]) - 1] < 0.99 * cb[-1]


# ---------------------------------------------------------------- cada criterio falla
def test_O4_fail_and_marginal():
    assert st(run(synth(f_occ=0.99)), "O4") == oa.FAIL          # sin espacio libre
    assert st(run(synth(f_occ=0.93)), "O4") == oa.MARG
    assert st(run(synth(npk=0.9)), "O4") == oa.MARG             # rho in (0.8, 1] con f0 ok
    assert st(run(synth(npk=1.2)), "O4") == oa.FAIL
    assert st(run(synth(), summ={"exploded": True}), "O4") == oa.FAIL
    assert st(run(synth().drop(columns="occ_frac_cells")), "O4") == oa.NA


def test_O5_fail_natality_tail():
    r = run(synth(birth_tail=120))
    assert st(r, "O5") in (oa.FAIL, oa.MARG)
    assert st(run(synth(birth_tail=200)), "O5") == oa.FAIL
    assert st(run(synth().drop(columns="births")), "O5") == oa.NA


def test_O6_fail_rebound():
    r = run(synth(rebound=0.3))
    assert st(r, "O6") == oa.FAIL
    assert r["O6"].detail.startswith("n_reb=") and "n_reb=0" not in r["O6"].detail


def test_O7_fail_not_extinct():
    r = run(synth(floor=5))
    assert st(r, "O7") == oa.FAIL
    assert st(r, "run_status") == "fail"


def test_A1_triggered_by_plateau():
    S = synth(npk=0.9, floor=0, t_ext=T + 10)       # declive tan lento que dura > 100 sem cerca del pico
    S["N"] = np.where(S.t >= 50, 0.9 * K, S.N)
    assert st(run(S), "A1") == oa.TRIG


def test_A2_triggered_by_rebound():
    r = run(synth(rebound=0.3))
    assert st(r, "A2") == oa.TRIG


def test_A3_triggered_when_fecundity_halves_only_after_peak():
    r = run(synth(birth_stop_early=65))
    assert st(r, "A3") == oa.TRIG
    assert st(run(synth()), "A3") == oa.CLEAR


def test_A4_triggered_by_social_deaths():
    p = preset("calhoun_C1")
    p = Params(**{**p.__dict__, "social_hazard": 0.1}) if hasattr(p, "__dict__") else p
    r = oa.evaluate_run_A(synth(social=True), p)
    assert st(r, "A4") == oa.TRIG
    assert st(oa.evaluate_run_A(synth(social=False), p), "A4") == oa.CLEAR


def test_O8_desirable():
    assert st(run(synth(t_ext=150)), "O8") == oa.PASS          # rho = 2
    assert st(run(synth(t_ext=80)), "O8") == oa.MARG           # rho = 0.6
    assert st(run(synth(t_ext=60)), "O8") == oa.FAIL           # rho = 0.2
    assert st(run(synth(floor=5)), "O8") == oa.NA


def test_O9_desirable():
    assert st(run(synth(young=True)), "O9") == oa.FAIL
    S = synth()
    S["N_f"] = 0.3 * S["N"]
    assert st(run(S), "O9") == oa.MARG                         # viejos pero < 0.5 hembras


def test_run_status_marginal():
    r = run(synth(f_occ=0.93))
    assert st(r, "run_status") == "marginal"


# ---------------------------------------------------------------- O8b reservado
def test_O8b_reserved_isolated():
    r = run(synth())
    assert "O8b" not in r and not any("O8b" in k for k in oa.flatten_A(r))
    per_run, agg = oa.evaluate_ensemble_A([synth()] * 3, P)
    assert "O8b" not in per_run.columns and "O8b" not in agg["criteria"]
    # la función principal no la referencia
    for f in (oa.evaluate_run_A, oa.evaluate_ensemble_A, oa.aggregate_A, oa.flatten_A):
        assert "reserved" not in inspect.getsource(f)
    assert oa.evaluate_reserved_A(synth(t_ext=200), P).status == oa.PASS     # N(66)/Npk = 0.89
    assert oa.evaluate_reserved_A(synth(t_ext=70), P).status == oa.FAIL
    assert oa.evaluate_reserved_A(synth(floor=5, t_ext=60), P).status == oa.FAIL


def test_no_out_of_scope_patterns():
    r = run(synth())
    for k in ("O1", "O2", "O3", "O10", "O11", "O13", "O13p", "O15", "O17p", "O8b", "O11b"):
        assert k not in r


# ---------------------------------------------------------------- ensamble
def test_ensemble_wilson_and_joint():
    good, bad = synth(), synth(floor=5)
    per_run, agg = oa.evaluate_ensemble_A([good] * 30, P)
    assert agg["joint"] and agg["P_ext"] == 1.0 and agg["criteria"]["O4"]["wilson_lo"] > 0.8
    assert agg["run_status"]["pass"]["k"] == 30
    lo, hi = oa.wilson(30, 30)
    assert np.isclose(agg["criteria"]["O5"]["wilson_lo"], lo) and hi == pytest.approx(1.0)
    # 10 % de corridas sin extinguir: Wilson lo de O7 (27/30) = 0.74 < 0.8 y P_ext = 0.9
    per_run, agg = oa.evaluate_ensemble_A([good] * 27 + [bad] * 3, P)
    assert agg["P_ext"] == pytest.approx(0.9) and not agg["essential_ok"]["O7"] and not agg["joint"]
    # n grande: 92 % extinguen, Wilson lo >= 0.8 pero P_ext >= 0.9 también: pasa; 85 %: P_ext < 0.9 falla
    _, agg = oa.evaluate_ensemble_A([good] * 92 + [bad] * 8, P)
    assert agg["essential_ok"]["O7"]
    _, agg = oa.evaluate_ensemble_A([good] * 85 + [bad] * 15, P)
    assert not agg["essential_ok"]["O7"]
    # P_ext >= 0.9 no basta: n chico, Wilson lo < 0.8
    _, agg = oa.evaluate_ensemble_A([good] * 9 + [bad], P)
    assert agg["P_ext"] == 0.9 and not agg["essential_ok"]["O7"]


def test_ensemble_accepts_tuples_and_param_lists():
    per_run, agg = oa.evaluate_ensemble_A([(synth(), {}), (synth(), {})], [P, P])
    assert len(per_run) == 2 and agg["n"] == 2


def test_error_never_passes():
    S = synth().drop(columns=["t"])
    with pytest.raises(KeyError):
        oa.evaluate_run_A(S, P)                      # sin t no hay serie: falla fuerte, no pasa en vacío
    S = synth()
    S["N_repro_f"] = "x"
    r = run(S)
    assert st(r, "A3") == oa.ERR and st(r, "run_status") == "fail"


# ---------------------------------------------------------------- datos reales (sólo funcionamiento)
@pytest.mark.slow
def test_runs_on_f2b_base_C1(tmp_path):
    """200 corridas de C1 (demografía vieja) con la serie completa: el evaluador corre sin ERR. No se reportan."""
    sys.path.insert(0, str(ROOT / "equipo" / "matematico"))
    from f2b_model_v2 import U2v2
    from u25.sweep import rep_seed
    from concurrent.futures import ProcessPoolExecutor
    ref = ROOT / "results_v2" / "f2b_base"
    meta = json.load(open(ref / "meta.json"))
    n = meta["n_reps"]
    with ProcessPoolExecutor(4) as ex:
        out = list(ex.map(_one, [(meta["base_seed"], meta["T"], r) for r in range(n)], chunksize=5))
    per_run, agg = oa.evaluate_ensemble_A(out, preset("calhoun_C1"))
    assert len(per_run) == n
    for c in oa.ESSENTIAL_A + oa.ANTI_A + oa.DESIRABLE_A:
        assert not (per_run[c] == oa.ERR).any(), c
    assert set(per_run.run_status) <= {"pass", "marginal", "fail"}
    assert "O8b" not in per_run.columns


def _one(args):
    sys.path.insert(0, str(ROOT / "equipo" / "matematico"))
    from f2b_model_v2 import U2v2
    from u25.sweep import rep_seed
    base_seed, T_, r = args
    p = preset("calhoun_C1")
    U = U2v2(p, rng=np.random.default_rng(rep_seed(base_seed, 0, r, False)))
    return U.run(T_)


def test_corrida_truncada_por_max_pop_falla_patrones_posteriores():
    """Si N alcanza max_pop (o summary['exploded']), O5-O9 y A2 son FAIL aunque la serie 'pasaría'."""
    S = synth()
    base = run(S)
    assert base["O5"].status == "PASS"
    for code in oa.TRUNC_FAIL_A:
        assert code == "A2" or base[code].status != oa.FAIL or code == "O9"
    for summ, p in ((dict(exploded=True), P), (None, Params(**{**P.__dict__, "max_pop": int(S.N.max()) - 1}))):
        r = run(S, p, summ)
        for code in ("O5", "O6", "O7", "O8", "O9", "A2"):
            assert r[code].status == oa.FAIL, code
        assert r["run_status"].status == "fail"
    assert set(oa.TRUNC_FAIL_A) == {"O5", "O6", "O7", "O8", "O9", "A2"}
