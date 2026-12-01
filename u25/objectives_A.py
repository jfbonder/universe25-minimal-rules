"""Evaluador único del paper A (Fase 12, etapa 12b).

Autocontenido a propósito: no importa nada de `u25.objectives` (evaluador del paper B), para que su SHA-256 congele
todo lo que puntúa. Sólo depende de numpy, pandas, scipy y `Params`.

Patrones (macro)
----------------
* Esenciales: O4 (N_pk/K_gamma <= 0.8 y f0 >= 0.10 en el pico; criterio genérico declarado), O5 (fin abrupto de la
  natalidad, con t_B99), O6 (sin rebote >= 0.1 N_pk e histéresis A_H <= 0.1), O7 (extinción antes de T; en el
  ensamble además P_ext >= 0.9) y los anti-patrones A1-A4.
* Deseables: O8 ((T_ext - t_pk)/t_pk >= 1) y O9 (sin jóvenes en el remanente, > 0.5 de hembras).
* Reservado: O8b, sólo en `evaluate_reserved_A` (no se llama desde `evaluate_run_A`, `evaluate_ensemble_A` ni
  aparece en ninguna salida por defecto).
* No implementados (fuera del paper A): O1-O3, O10, O11, O13*, O15 y todo lo de estado interno o conducta.

Definiciones
------------
* t_pk = semana del máximo de N suavizado (media móvil centrada de 5 semanas); un solo t_pk. N_pk = max N.
* Fin de la natalidad = t_B99 (semana en que se acumula el 99 % de los nacimientos).
* K_gamma = m_c * L^2.

Salidas
-------
Por corrida (`evaluate_run_A`): estado por criterio (PASS/MARG/FAIL/NA/ERR; anti-patrones TRIGGERED/CLEAR/NA/ERR) y
estado global `run_status` en {"pass", "marginal", "fail"}:
  pass     = todos los esenciales PASS y ningún anti-patrón disparado;
  marginal = ningún esencial FAIL/NA/ERR ni anti-patrón disparado, pero alguno MARG;
  fail     = cualquier otro caso (NA y ERR cuentan como fallo).
Ensamble (`evaluate_ensemble_A`): tasas con intervalo de Wilson al 95 % y criterio conjunto = todos los esenciales con
cota inferior de Wilson >= 0.8 (la tasa cuenta sólo PASS / CLEAR sobre n corridas; NA y ERR en el denominador) y, para
O7, además P_ext >= 0.9.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from .params import Params

PASS, MARG, FAIL, NA, ERR = "PASS", "MARG", "FAIL", "NA", "ERR"
TRIG, CLEAR = "TRIGGERED", "CLEAR"

ESSENTIAL_A = ["O4", "O5", "O6", "O7"]
ANTI_A = ["A1", "A2", "A3", "A4"]
DESIRABLE_A = ["O8", "O9"]
SMOOTH_W = 5
LOWER_WILSON_MIN = 0.8
P_EXT_MIN = 0.9


class Result(NamedTuple):
    status: str
    value: float = float("nan")
    detail: str = ""


def _nan(x) -> bool:
    try:
        return x is None or (isinstance(x, (float, np.floating)) and math.isnan(x))
    except TypeError:
        return False


def _col(S, name):
    return S[name].to_numpy(float) if name in S.columns else None


def centered_ma(x, w: int = SMOOTH_W) -> np.ndarray:
    """Media móvil centrada de w pasos con ventana truncada en los bordes."""
    x = np.asarray(x, float)
    n = x.size
    h = w // 2
    c = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.clip(np.arange(n) - h, 0, n)
    hi = np.clip(np.arange(n) + h + 1, 0, n)
    return (c[hi] - c[lo]) / (hi - lo)


def back_sum(x, w: int = 4) -> np.ndarray:
    """sum_{u=t-w+1..t} x(u), truncada al inicio."""
    x = np.asarray(x, float)
    c = np.concatenate([[0.0], np.cumsum(x)])
    lo = np.clip(np.arange(x.size) - w + 1, 0, x.size)
    return c[np.arange(x.size) + 1] - c[lo]


def _first(mask, t):
    i = np.flatnonzero(mask)
    return (float(t[i[0]]), int(i[0])) if i.size else (np.nan, -1)


def _at(ct, x, tt):
    if x is None or _nan(tt):
        return np.nan
    i = np.searchsorted(ct["t"], tt)
    return float(x[i]) if i < len(x) and ct["t"][i] == tt else np.nan


# patrones que dependen de la dinámica posterior al pico: FAIL si la corrida llegó a max_pop (decisión del autor)
TRUNC_FAIL_A = ("O5", "O6", "O7", "O8", "O9", "A2")


# ------------------------------------------------------------------ instantes característicos
def characteristic_times_A(S: pd.DataFrame, params: Params) -> dict:
    t = S["t"].to_numpy(float)
    N = S["N"].to_numpy(float)
    births = _col(S, "births")
    concs = _col(S, "conceptions")
    ct = dict(t=t, N=N, Ns=centered_ma(N))
    ct["B4"] = back_sum(births) if births is not None else None
    ct["C4"] = back_sum(concs) if concs is not None else None
    ct["K"] = params.grid_size ** 2 * params.m_c
    alive = np.flatnonzero(N > 0)
    ct["i_end"] = int(alive[-1]) if alive.size else 0
    ct["t_end"] = float(t[ct["i_end"]])
    ct["extinct"] = bool(N[-1] == 0)
    ct["N0"] = float(N[0])
    i_pk = int(np.argmax(ct["Ns"]))                     # t_pk: máximo de N suavizado
    ct.update(i_pk=i_pk, t_pk=float(t[i_pk]), N_pk=float(N.max()))
    ct["t_lag"], _ = _first(N >= 2 * N[0], t)
    ct["t_A"] = _first((births > 0) & (t > 0), t)[0] if births is not None else np.nan
    ct["t_Bmax"] = np.nan
    ct["t_B0_first"] = np.nan
    X = ct["B4"]
    if X is not None and X.max() > 0:
        ib = int(np.argmax(X))
        ct["t_Bmax"] = float(t[ib])
        low = X < 0.01 * X.max()
        f = np.flatnonzero(low[ib:])
        ct["t_B0_first"] = float(t[ib + f[0]]) if f.size else np.nan
    if births is not None and births.sum() > 0:
        cb = np.cumsum(births)
        ct["t_B99"] = float(t[int(np.searchsorted(cb, 0.99 * cb[-1]))])
    else:
        ct["t_B99"] = np.nan
    ct["t1"] = max(ct["t_lag"], 1.0) if np.isfinite(ct["t_lag"]) else ct["t_A"]
    ct["t2"] = _first((t > ct["t1"]) & (N >= 0.3 * ct["N_pk"]), t)[0] if np.isfinite(ct["t1"]) else np.nan
    return ct


# ------------------------------------------------------------------ esenciales
def eval_O4(S, p, ct, summary):
    """PASS: rho = N_pk/K <= 0.8 y f0 = 1 - occ_frac_cells(t_pk) >= 0.10. MARG: rho <= 0.8 y 0.05 <= f0 < 0.10, o
    0.8 < rho <= 1 y f0 >= 0.10. FAIL en otro caso o si la corrida explotó. NA si falta occ_frac_cells."""
    rho = ct["N_pk"] / ct["K"]
    if summary.get("exploded", False):
        return Result(FAIL, rho, "exploded")
    if "occ_frac_cells" not in S:
        return Result(NA, rho, "falta occ_frac_cells")
    f0 = 1.0 - float(S["occ_frac_cells"].iloc[ct["i_pk"]])
    if rho <= 0.8 and f0 >= 0.10:
        st = PASS
    elif (rho <= 0.8 and 0.05 <= f0 < 0.10) or (0.8 < rho <= 1.0 and f0 >= 0.10):
        st = MARG
    else:
        st = FAIL
    return Result(st, rho, f"f0={f0:.3f}")


def eval_O5(S, p, ct):
    """Fin abrupto de la natalidad en t_B99. Delta5 = (t_B99 - t_pk)/t_pk, nu5 = N(t_B99)/N_pk. PASS: nu5 >= 0.7 y
    Delta5 <= 0.5; MARG: nu5 >= 0.5 y Delta5 <= 1; FAIL si no, o si el máximo de natalidad cae después de t_pk."""
    if ct["B4"] is None:
        return Result(NA, np.nan, "falta births")
    tB = ct["t_B99"]
    if _nan(tB):
        return Result(FAIL, np.nan, "sin nacimientos")
    if ct["t_Bmax"] > ct["t_pk"]:
        return Result(FAIL, np.nan, "t_Bmax > t_pk")
    d5 = (tB - ct["t_pk"]) / ct["t_pk"]
    nu5 = _at(ct, ct["N"], tB) / ct["N_pk"]
    if nu5 >= 0.7 and d5 <= 0.5:
        st = PASS
    elif nu5 >= 0.5 and d5 <= 1.0:
        st = MARG
    else:
        st = FAIL
    return Result(st, nu5, f"Delta5={d5:.3f} t_B99={tB:.0f}")


def _rises(x, amp) -> int:
    """Subidas > amp desde el mínimo corriente; tras cada una se exige caer amp desde el máximo antes de otra."""
    cnt, up, ref = 0, False, x[0]
    for v in x:
        if not up:
            ref = min(ref, v)
            if v - ref > amp:
                cnt += 1
                up, ref = True, v
        else:
            ref = max(ref, v)
            if ref - v > amp:
                up, ref = False, v
    return cnt


def n_rebounds(ct) -> int:
    """Rebotes post-pico de N suavizado con amplitud >= 0.10 N_pk (picos con prominencia o subidas desde el
    mínimo corriente; máximo de ambos conteos)."""
    m = (ct["t"] > ct["t_pk"]) & (ct["t"] <= ct["t_end"])
    x = ct["Ns"][m]
    if x.size < 3:
        return 0
    amp = 0.10 * ct["N_pk"]
    pk, _ = find_peaks(x, prominence=amp)
    return int(max(pk.size, _rises(x, amp)))


def hysteresis_AH(ct):
    """Cociente medio natalidad per cápita en la bajada / en la subida a los niveles 0.2, 0.35, 0.5 de N_pk."""
    if ct["B4"] is None:
        return np.nan
    t, N = ct["t"], ct["N"]
    b = ct["B4"] / (4 * np.maximum(N, 1))
    post = np.flatnonzero(t > ct["t_pk"])
    if post.size == 0:
        return np.nan
    ratios = []
    for lv in (0.2, 0.35, 0.5):
        up = np.flatnonzero((t <= ct["t_pk"]) & (N >= lv * ct["N_pk"]))
        if up.size == 0:
            continue
        bu = b[up[0]]
        if bu <= 0:
            continue
        x = N[post] / ct["N_pk"]
        near = post[np.abs(x - lv) <= 0.05]
        bd = b[near].mean() if near.size else b[post[np.argmin(np.abs(x - lv))]]
        ratios.append(bd / bu)
    return float(np.mean(ratios)) if ratios else np.nan


def eval_O6(S, p, ct):
    nreb = n_rebounds(ct)
    ct["n_reb"] = nreb
    AH = hysteresis_AH(ct)
    if _nan(AH):
        return Result(NA, nreb, "A_H NA")
    if nreb == 0 and AH <= 0.10:
        st = PASS
    elif nreb == 0 and AH <= 0.25:
        st = MARG
    else:
        st = FAIL
    return Result(st, AH, f"n_reb={nreb}")


def eval_O7(S, p, ct):
    """Por corrida: extinción antes de T (N final = 0). La condición P_ext >= 0.9 es del ensamble."""
    ok = ct["extinct"]
    return Result(PASS if ok else FAIL, ct["t_end"] + 1 if ok else np.nan, "" if ok else "censurada")


# ------------------------------------------------------------------ deseables
def eval_O8(S, p, ct):
    """rho8 = (T_ext - t_pk)/t_pk, con T_ext = primera semana con N = 0. PASS >= 1; MARG >= 0.5. NA si no se extingue."""
    if not ct["extinct"]:
        return Result(NA, np.nan, "no extinta")
    rho8 = (ct["t_end"] + 1 - ct["t_pk"]) / ct["t_pk"]
    st = PASS if rho8 >= 1.0 else MARG if rho8 >= 0.5 else FAIL
    return Result(st, rho8, "")


def eval_O9(S, p, ct):
    """En la primera semana post-pico con N <= 5 % N_pk y N > 0: remanente sin jóvenes (edad mínima >= 0.8
    (t - t_B99)) y fracción de hembras > 0.5. PASS ambas; MARG sólo la primera; FAIL si no."""
    amin = _col(S, "age_min")
    if amin is None or "N_f" not in S:
        return Result(NA, np.nan, "falta age_min/N_f")
    t, N = ct["t"], ct["N"]
    idx = np.flatnonzero((t > ct["t_pk"]) & (N <= 0.05 * ct["N_pk"]) & (N > 0))
    if idx.size == 0:
        return Result(NA, np.nan, "N no cae a 5% con vivos")
    k = idx[0]
    f9 = float(S["N_f"].iloc[k] / N[k])
    if _nan(ct["t_B99"]):
        return Result(FAIL, f9, "t_B99 NaN")
    old = amin[k] >= 0.8 * (t[k] - ct["t_B99"])
    st = PASS if (old and f9 > 0.5) else MARG if old else FAIL
    return Result(st, f9, f"age_min={amin[k]:.0f} t9-tB99={t[k] - ct['t_B99']:.0f}")


# ------------------------------------------------------------------ anti-patrones
def eval_A1(S, p, ct):
    t = ct["t"]
    m = (t >= ct["t_pk"]) & (t <= ct["t_end"])
    pplat = float(np.mean(np.abs(ct["Ns"][m] / ct["N_pk"] - 1) <= 0.10)) if m.any() else 0.0
    trig = pplat >= 0.8 and (ct["t_end"] - ct["t_pk"]) >= 100 and ct["N_pk"] / ct["K"] >= 0.8
    return Result(TRIG if trig else CLEAR, pplat, "")


def eval_A2(S, p, ct):
    if ct["B4"] is None:
        return Result(NA, np.nan, "falta births")
    nreb = ct.get("n_reb", n_rebounds(ct))
    B4, t = ct["B4"], ct["t"]
    regrow = False
    if not _nan(ct["t_B0_first"]):
        regrow = bool(np.any((t > ct["t_B0_first"]) & (B4 >= 0.10 * B4.max())))
    return Result(TRIG if (regrow or nreb >= 2) else CLEAR, nreb, f"rebrote_natalidad={regrow}")


def eval_A3(S, p, ct):
    if ct["B4"] is None or "N_repro_f" not in S:
        return Result(NA, np.nan, "faltan columnas")
    t = ct["t"]
    nf = _col(S, "N_repro_f")
    bf = np.where(nf > 0, ct["B4"] / (4 * np.maximum(nf, 1)), np.nan)
    if _nan(ct["t1"]) or _nan(ct["t2"]):
        return Result(NA, np.nan, "W_B indefinida")
    wb = (t >= ct["t1"]) & (t <= ct["t2"]) & np.isfinite(bf)
    if not wb.any():
        return Result(NA, np.nan, "W_B vacía")
    bB = float(np.median(bf[wb]))
    low = np.nan_to_num(bf, nan=0.0) < 0.5 * bB
    th = np.nan
    for i in np.flatnonzero(t > ct["t1"]):
        if i + 4 <= len(t) and low[i:i + 4].all():
            th = float(t[i])
            break
    trig = ct["extinct"] if _nan(th) else th > ct["t_pk"] + 2
    return Result(TRIG if trig else CLEAR, th, f"b_B={bB:.3f}")


def eval_A4(S, p, ct):
    if not (p.social_hazard > 0 or p.social_mortality_factor > 0):
        return Result(CLEAR, 0.0, "NA estructural (sin mortalidad social)")
    ds, d = _col(S, "deaths_social_exp"), _col(S, "deaths")
    if ds is None or d is None:
        return Result(NA, np.nan, "falta deaths_social_exp")
    m = (ct["t"] >= ct["t_pk"]) & (ct["t"] <= ct["t_end"] + 1)
    tot = d[m].sum()
    phi = float(ds[m].sum() / tot) if tot > 0 else 0.0
    return Result(TRIG if phi >= 0.5 else CLEAR, phi, "")


# ------------------------------------------------------------------ corrida
def _prep(series, params):
    p = params or Params()
    S = series.sort_values("t").reset_index(drop=True)
    return p, S, characteristic_times_A(S, p)


def evaluate_run_A(series: pd.DataFrame, params: Params | None = None, summary: dict | None = None) -> dict:
    """Evalúa O4-O7, O8-O9 y A1-A4 sobre una corrida. Devuelve {código: Result} más 'run_status' (Result cuyo
    status es 'pass' | 'marginal' | 'fail') y '_times'. Un criterio roto da ERR (nunca aprueba). NO calcula O8b."""
    summary = summary or {}
    p, S, ct = _prep(series, params)
    out = {}
    # corrida truncada por el tope max_pop: la dinámica posterior no existe -> FAIL en los patrones que dependen de ella
    truncated = bool(summary.get("exploded", False)) or bool(ct["N"].max() > p.max_pop)

    def safe(code, f, *a):
        try:
            if truncated and code in TRUNC_FAIL_A:
                out[code] = Result(FAIL, np.nan, "truncada por max_pop")
                return
            out[code] = f(S, p, ct, *a)
        except Exception as e:  # noqa: BLE001
            out[code] = Result(ERR, np.nan, f"error: {type(e).__name__}: {e}")

    safe("O4", eval_O4, summary)
    for code, f in (("O5", eval_O5), ("O6", eval_O6), ("O7", eval_O7), ("O8", eval_O8), ("O9", eval_O9),
                    ("A1", eval_A1), ("A2", eval_A2), ("A3", eval_A3), ("A4", eval_A4)):
        safe(code, f)
    ess = [out[k].status for k in ESSENTIAL_A]
    anti = [out[k].status for k in ANTI_A]
    if all(s == PASS for s in ess) and all(s == CLEAR for s in anti):
        st = "pass"
    elif all(s in (PASS, MARG) for s in ess) and all(s == CLEAR for s in anti):
        st = "marginal"
    else:
        st = "fail"
    out["run_status"] = Result(st, float(st == "pass"), "")
    out["_times"] = {k: ct[k] for k in ("t_pk", "N_pk", "t_B99", "t_Bmax", "t_end", "extinct", "N0")}
    return out


def evaluate_reserved_A(series: pd.DataFrame, params: Params | None = None) -> Result:
    """Patrón RESERVADO O8b: nu8b = N(t_pk + round(0.31 t_pk))/N_pk >= 0.8 (Calhoun 0.93). PASS >= 0.8,
    MARG >= 0.6, FAIL si no. Se corre una sola vez sobre los ensambles de producción, con los parámetros
    congelados. No lo llama ninguna otra función de este módulo y no se imprime ni se registra acá."""
    p, S, ct = _prep(series, params)
    tt = ct["t_pk"] + round(0.31 * ct["t_pk"])
    if tt > ct["t_end"]:
        if not ct["extinct"]:
            return Result(NA, np.nan, "censurada antes de t")
        nu = 0.0
    else:
        nu = _at(ct, ct["N"], tt) / ct["N_pk"]
        if _nan(nu):
            return Result(NA, np.nan, "t no registrado")
    return Result(PASS if nu >= 0.80 else MARG if nu >= 0.60 else FAIL, nu, "")


def flatten_A(res: dict) -> dict:
    row = {}
    for k, v in res.items():
        if k == "_times":
            row.update(v)
        else:
            row[k] = v.status
            row[f"{k}_val"] = v.value
            row[f"{k}_detail"] = v.detail
    return row


# ------------------------------------------------------------------ ensamble
def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    ph = k / n
    d = 1 + z * z / n
    cen = (ph + z * z / (2 * n)) / d
    hw = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return cen - hw, cen + hw


def aggregate_A(per_run: pd.DataFrame) -> dict:
    """Agregado de un ensamble a partir de la tabla por corrida (salida de `evaluate_ensemble_A`)."""
    n = len(per_run)
    agg = {"n": n, "criteria": {}}

    def rate(k):
        lo, hi = wilson(k, n)
        return dict(k=int(k), rate=k / n if n else float("nan"), wilson_lo=lo, wilson_hi=hi)

    for code in ESSENTIAL_A + DESIRABLE_A:
        s = per_run[code]
        d = rate((s == PASS).sum())
        d["k_pass_or_marg"] = int(s.isin([PASS, MARG]).sum())
        d["k_na"] = int((s == NA).sum())
        d["k_err"] = int((s == ERR).sum())
        agg["criteria"][code] = d
    for code in ANTI_A:
        s = per_run[code]
        d = rate((s == CLEAR).sum())     # tasa de ausencia del anti-patrón
        d["k_triggered"] = int((s == TRIG).sum())
        d["k_err"] = int((s == ERR).sum())
        agg["criteria"][code] = d
    agg["run_status"] = {s: rate((per_run["run_status"] == s).sum()) for s in ("pass", "marginal", "fail")}
    p_ext = float(per_run["O7"].eq(PASS).mean()) if n else float("nan")
    agg["P_ext"] = p_ext
    ok = {c: agg["criteria"][c]["wilson_lo"] >= LOWER_WILSON_MIN for c in ESSENTIAL_A + ANTI_A}
    ok["O7"] = ok["O7"] and p_ext >= P_EXT_MIN
    agg["essential_ok"] = ok
    agg["joint"] = bool(all(ok.values()))
    return agg


def evaluate_ensemble_A(runs, params: Params | list | None = None) -> tuple[pd.DataFrame, dict]:
    """runs: iterable de (series, summary) o de series. params: Params único o lista (una por corrida).
    Devuelve (tabla por corrida, agregado con Wilson y criterio conjunto)."""
    runs = list(runs)
    rows = []
    for i, r in enumerate(runs):
        series, summ = r if isinstance(r, tuple) else (r, {})
        p = params[i] if isinstance(params, (list, tuple)) else params
        rows.append({"run": i, **flatten_A(evaluate_run_A(series, p, summ))})
    per_run = pd.DataFrame(rows)
    return per_run, aggregate_A(per_run)
