"""Figuras del paper A (manuscrito_A/figs/*.pdf) con los ensambles de PRODUCCIÓN (results_v3/prod_A).

Uso:
  python figs_A.py snapshot      # corre 12 réplicas de A_core (semillas SeedSequence([13800, r])) y guarda la
                                 # instantánea en t_pk de la más representativa (results/fisico_estadistico_figsA/)
  python figs_A.py [fig ...]     # fig en {scheme, timecourse, necessity, alpha, robustness, heldout, text,
                                 # summary}; sin args: todas (y el JSON de números se reescribe desde cero)

Evaluador: u25/objectives_A.evaluate_run_A (sin modificar; SHA-256 en el JSON de números). O8b NO se recalcula:
la figura del patrón reservado lee results_v3/prod_A/analysis/reserved_O8b.json (calculado una sola vez por
prod_A_confirm.py --reserved). Tasas = PASS (CLEAR en los anti-patrones) / n, IC de Wilson 95 %; criterio conjunto
= OA.aggregate_A. Evaluaciones por corrida cacheadas en results/fisico_estadistico_figsA/eval/*.csv
(prod_A_eval.py las calcula en paralelo); números de leyendas y texto en
results/fisico_estadistico_figsA/figs_A_numbers.json; resumen de robustez y Morris en
results/fisico_estadistico_figsA/robustness_morris_A.json.

Datos (todos de producción salvo donde se indica):
  scheme:      instantánea de 12 corridas aparte (base_seed 13800; la producción no guarda posiciones).
  timecourse:  prod_A/confirm/ref (n = 200, base_seed 25100).
  necessity:   prod_A/confirm/{ref, rm_damage, rm_stateconc, rm_longlife, rm_alpha, null_randmove} (n = 200).
  alpha:       prod_A/alpha/a* (n = 100) + escalas de movilidad results/fisico_estadistico_figsA/alpha_scales.json
               (prod_A_alpha_scales.py).
  robustness:  (a) prod_A/mobil/ms* (n = 200); (b) prod_A/rec/r* y prod_A/alpha/a12 como r = 0.001 (n = 100);
               (c) results_v3/a3_herencia (n = 200; exploratorio previo al depósito, sin ensamble de producción);
               (d, e) prod_A/demog/* (n = 200); (f) prod_A/size/L* (n = 60).
  heldout:     prod_A/analysis/reserved_O8b.json (sólo lectura).
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle, FancyArrowPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from u25.params import Params, preset  # noqa: E402
from u25.model import Universe  # noqa: E402
from u25 import objectives_A as OA  # noqa: E402
from a12b_runner import load_ensemble  # noqa: E402

V3 = REPO / "results_v3"
PROD = V3 / "prod_A"
SUMF = REPO / "results/fisico_estadistico_figsA/robustness_morris_A.json"
OUT = REPO / "results/fisico_estadistico_figsA"
FIGS = REPO / "manuscrito_A/figs"
NUMF = OUT / "figs_A_numbers.json"
SHA = hashlib.sha256(open(REPO / "u25/objectives_A.py", "rb").read()).hexdigest()

# ----------------------------------------------------------------------------- estilo (sobrio, legible en B/N)
TW = 390 / 72.27          # ancho de texto de elsarticle preprint 12pt (pulgadas)
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
C1, C2, C3 = "#1757ac", "#e76624", "#7f7f7f"      # azul oscuro, naranja, gris: también separables en grises
SEQ = LinearSegmentedColormap.from_list("seqblue", ["#f4f8fd", "#9dc8f7", "#2370cd", "#0e3d7e"])
plt.rcParams.update({
    "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "lines.linewidth": 1.2, "pdf.fonttype": 42,
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "legend.frameon": False,
})

# patrones nombrados en palabras (sin IDs) en el orden de la Tabla de patrones
NAMES = {"O4": "Peak below capacity", "O5": "Abrupt end of births", "O6": "Decline without rebound",
         "O7": "Extinction", "A1": "No plateau at capacity", "A2": "No renewed breeding",
         "A3": "No late slowdown", "A4": "No collapse by social deaths", "O8": "Long decline",
         "O9": "Old, mostly female survivors", "ESS": "All essential patterns"}
ESS, ANTI, DES = OA.ESSENTIAL_A, OA.ANTI_A, OA.DESIRABLE_A
CODES = ESS + ANTI + DES


def panel_label(ax, s, x=-0.02, y=1.02):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", ha="right", va="bottom")


def wilson(k, n):
    return OA.wilson(k, n)


def newcombe(k1, n1, k2, n2):
    """IC de Newcombe (método 10) de p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


# ----------------------------------------------------------------------------- evaluación (cacheada)
def eval_ens(d: Path) -> pd.DataFrame:
    """Tabla por corrida con evaluate_run_A (O8b nunca). Cache en OUT/eval/<ruta>.csv."""
    d = Path(d)
    slug = str(d.relative_to(REPO)).replace("/", "__")
    cf = OUT / "eval" / f"{slug}.csv"
    nr = len(list((d / "runs").glob("r*.npz")))
    if cf.exists():
        df = pd.read_csv(cf)
        if len(df) == nr:
            return _fix_status(df)
    runs, meta = load_ensemble(d)
    p = Params.from_dict(meta["params"])
    rows = []
    for i, (S, summ) in enumerate(runs):
        res = OA.evaluate_run_A(pd.DataFrame(S), p, summ)
        row = {"rep": summ.get("rep", i), "exploded": bool(summ.get("exploded", False))}
        row.update(OA.flatten_A(res))
        row["rho"] = res["O4"].value
        det = res["O4"].detail
        row["f0"] = float(det.split("=")[1]) if det.startswith("f0=") else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    cf.parent.mkdir(parents=True, exist_ok=True)
    df[[c for c in df.columns if not c.endswith("_detail")]].to_csv(cf, index=False)
    return _fix_status(pd.read_csv(cf))


def _fix_status(df):
    """read_csv lee el estado "NA" como NaN: se restituye en las columnas de estado."""
    for c in CODES + ["run_status"]:
        if c in df:
            df[c] = df[c].fillna(OA.NA)
    return df


def rates(df: pd.DataFrame) -> dict:
    n = len(df)
    out = {}
    for c in CODES + ["ESS"]:
        if c == "ESS":
            k = int((df["run_status"] == "pass").sum())
        elif c in ANTI:
            k = int((df[c] == OA.CLEAR).sum())
        else:
            k = int((df[c] == OA.PASS).sum())
        lo, hi = wilson(k, n)
        out[c] = dict(k=k, n=n, f=k / n, lo=lo, hi=hi)
    k = int(df["extinct"].astype(bool).sum())
    lo, hi = wilson(k, n)
    out["P_ext"] = dict(k=k, n=n, f=k / n, lo=lo, hi=hi)
    def med(v):
        v = np.asarray(v, float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
    out["med"] = {c: med(df[c]) for c in ("t_pk", "N_pk", "t_B99", "t_end", "rho", "f0")}
    ext = df["extinct"].astype(bool)
    T_ext = np.where(ext, df["t_end"] + 1, np.nan)                       # primera semana con N = 0
    out["med"]["T_ext"] = med(T_ext)
    out["med"]["tB99_minus_tpk"] = med(df["t_B99"] - df["t_pk"])
    out["med"]["Text_over_tpk"] = med(T_ext / df["t_pk"])
    out["med"]["decline_over_growth"] = med((T_ext - df["t_pk"]) / df["t_pk"])
    out["rho_min"] = float(np.nanmin(df["rho"])) if np.isfinite(df["rho"]).any() else float("nan")
    out["n_truncated"] = int(df["exploded"].astype(bool).sum())
    ag = OA.aggregate_A(df)
    out["joint"] = bool(ag["joint"])
    out["essential_ok"] = {k: bool(v) for k, v in ag["essential_ok"].items()}
    return out


NUM: dict = {}


def save_num():
    old = json.load(open(NUMF)) if NUMF.exists() else {}
    old.update(NUM)
    old.update(evaluator="u25/objectives_A.evaluate_run_A", evaluator_sha256=SHA, O8b="no calculado (reservado)")
    NUMF.parent.mkdir(parents=True, exist_ok=True)
    json.dump(old, open(NUMF, "w"), indent=1, default=float)


def savefig(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)
    print("->", FIGS / f"{name}.pdf")


# ============================================================================= instantánea en t_pk
SNAP = OUT / "snapshot"
SNAP_SEED = 13800       # fuera de 12001-12300, 13100, 13700 y 25100-25700 (producción)


def run_snapshot(nrep=12):
    p = preset("A_core")
    base = rates(eval_ens(V3 / "a12c/necesidad/base_n200"))["med"]
    best = None
    for rep in range(nrep):
        U = Universe(p, rng=np.random.default_rng(np.random.SeedSequence([SNAP_SEED, rep])))
        st = {}

        def cb(U):
            if U.t <= 120:
                st[U.t] = (U.x.copy(), U.y.copy(), U.s.copy(), U.age.copy())
        S, summ = U.run(p.T, callback=cb)
        res = OA.evaluate_run_A(S, p, summ)
        tpk = int(res["_times"]["t_pk"])
        rho = res["O4"].value
        f0 = float(res["O4"].detail.split("=")[1])
        score = abs(rho / base["rho"] - 1) + abs(f0 / base["f0"] - 1) + abs(tpk / base["t_pk"] - 1)
        ok = res["run_status"].status == "pass"
        print(f"rep {rep}: tpk={tpk} rho={rho:.3f} f0={f0:.3f} status={res['run_status'].status} score={score:.3f}")
        if ok and (best is None or score < best[0]) and tpk in st:
            best = (score, rep, tpk, rho, f0, st[tpk], S)
    score, rep, tpk, rho, f0, (x, y, s, age), S = best
    SNAP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SNAP / "snapshot_tpk.npz", x=x, y=y, s=s, age=age, t=tpk, rep=rep, base_seed=SNAP_SEED,
                        rho=rho, f0=f0, L=p.grid_size, nest_period=p.nest_period, m_c=p.m_c)
    json.dump(dict(rep=rep, base_seed=SNAP_SEED, seed="SeedSequence([13800, rep])", t_pk=tpk, rho=rho, f0=f0,
                   N=int(x.size), criterion="corrida 'pass' más cercana a las medianas de base_n200 (rho, f0, t_pk)",
                   medians_base=base), open(SNAP / "snapshot_tpk.json", "w"), indent=1, default=float)
    print("snapshot rep", rep, "t_pk", tpk)


# ============================================================================= fig:scheme
def fig_scheme():
    z = np.load(SNAP / "snapshot_tpk.npz")
    L, mc = int(z["L"]), int(z["m_c"])
    x, y, s = z["x"], z["y"], z["s"]
    occ = np.bincount(x * L + y, minlength=L * L).reshape(L, L)
    ssum = np.bincount(x * L + y, weights=s, minlength=L * L).reshape(L, L)
    sbar = np.where(occ > 0, ssum / np.maximum(occ, 1), np.nan)
    f_empty = float((occ == 0).mean())
    NUM["scheme"] = dict(t_pk=int(z["t"]), N=int(x.size), rho=float(z["rho"]), f_empty=f_empty,
                         occ_max=int(occ.max()), frac_cells_over_mc=float((occ > mc).mean()),
                         frac_mice_in_cells_over_mc=float(occ[occ > mc].sum() / occ.sum()),
                         sbar_all=float(s.mean()), rep=int(z["rep"]), base_seed=int(z["base_seed"]))

    fig = plt.figure(figsize=(TW, 2.9))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.5], left=0.085, right=0.99, top=0.9, bottom=0.14,
                          wspace=0.62, hspace=0.8)
    # (a) cuatro reglas
    a1 = fig.add_subplot(gs[0, 0])
    m = np.linspace(0, 32, 200)
    r_, g_ = 0.001, 0.15
    a1.plot(m, r_ - g_ * np.clip(m - mc, 0, None), color=C1)
    a1.axhline(0, color=GRID, lw=0.6)
    a1.axvline(mc, color=INK2, lw=0.6, ls=":")
    a1.text(mc + 1, -2.3, "$m_c$", fontsize=6.5, color=INK2)
    a1.set_xlabel("mice in cell, $m$"); a1.set_ylabel(r"$\Delta s$ per week")
    a1.set_title("1. Crowding damage", loc="left", fontsize=7)
    a1.set_ylim(-2.5, 0.4)
    panel_label(a1, "a", x=-0.38, y=1.12)

    a2 = fig.add_subplot(gs[0, 1])
    sf = np.linspace(0, 1, 50)
    for sm, ls, lab in ((1.0, "-", "$s_m=1$"), (0.5, "--", "$s_m=0.5$")):
        a2.plot(sf, 0.105 * sf * sm, color=C1, ls=ls, label=lab)
    a2.set_xlabel("state of female, $s_f$"); a2.set_ylabel("conception prob.")
    a2.set_title("2. State-proportional\n    conception", loc="left", fontsize=7)
    a2.legend(loc="upper left", handlelength=1.6)

    a3 = fig.add_subplot(gs[1, 0])
    age = np.linspace(0, 200, 300)
    a3.axvspan(6, 80, color="#e8eef7", lw=0)
    a3.text(43, 0.82, "breeding", ha="center", fontsize=6, color=INK2)
    a3.plot(age, 1 / (1 + np.exp(-0.15 * (age - 120))), color=C1)
    a3.set_xlabel("age (weeks)"); a3.set_ylabel("weekly death prob.")
    a3.set_title("3. Long life", loc="left", fontsize=7)
    a3.set_ylim(0, 1.02)

    a4 = fig.add_subplot(gs[1, 1])
    a4.set_xlim(-0.5, 2.5); a4.set_ylim(-0.5, 2.5); a4.set_aspect("equal")
    for i in range(4):
        a4.plot([i - 0.5, i - 0.5], [-0.5, 2.5], color=GRID, lw=0.6)
        a4.plot([-0.5, 2.5], [i - 0.5, i - 0.5], color=GRID, lw=0.6)
    a4.plot([1], [1], "o", ms=6, color=C2, mec=INK, mew=0.5)
    for (cx, cy) in ((1.95, 1.9), (2.1, 1.75)):
        a4.plot([cx + 0.12], [cy], "o", ms=4.5, color=C1, mec=INK, mew=0.4)
    a4.plot([0], [0], "o", ms=4.5, color="white", mec=INK2, mew=0.6)
    a4.add_patch(FancyArrowPatch((1.15, 1.15), (1.8, 1.75), arrowstyle="-|>", mutation_scale=7, lw=1.4, color=INK))
    a4.add_patch(FancyArrowPatch((0.88, 0.88), (0.25, 0.25), arrowstyle="-|>", mutation_scale=5, lw=0.6, color=INK2))
    a4.set_xlabel(r"move with weight $1+\alpha\sum_j F_{ij}$", fontsize=6.3)
    a4.set_xticks([]); a4.set_yticks([])
    a4.text(2.0, 2.45, "familiar", ha="center", va="top", fontsize=5.3, color=INK2)
    a4.text(0.0, -0.4, "stranger", ha="center", va="bottom", fontsize=5.3, color=INK2)
    for sp in a4.spines.values():
        sp.set_visible(False)
    a4.set_title("4. Attraction", loc="left", fontsize=7)

    # (b) instantánea
    ab = fig.add_subplot(gs[:, 2])
    ab.set_xlim(-0.5, L - 0.5); ab.set_ylim(-0.5, L - 0.5); ab.set_aspect("equal")
    ab.add_patch(Rectangle((-0.5, -0.5), L, L, fill=False, lw=0.8, ec=INK2))
    for i in range(L + 1):
        ab.plot([i - 0.5, i - 0.5], [-0.5, L - 0.5], color="#eeeeee", lw=0.3, zorder=0)
        ab.plot([-0.5, L - 0.5], [i - 0.5, i - 0.5], color="#eeeeee", lw=0.3, zorder=0)
    ii, jj = np.nonzero(occ)
    smax = 2.6      # tamaño máximo (diámetro en celdas, puede desbordar la celda)
    size_of = lambda n: (np.sqrt(n / occ.max()) * smax * 72 / L * (ab.get_position().width * TW) * 0.95) ** 2  # noqa
    sc = ab.scatter(ii, jj, s=size_of(occ[ii, jj]), c=sbar[ii, jj], cmap=SEQ.reversed(), vmin=0, vmax=1,
                    edgecolors=INK, linewidths=0.3, zorder=3)
    ab.set_xticks([]); ab.set_yticks([])
    for sp in ab.spines.values():
        sp.set_visible(False)
    ab.set_title(f"Peak: week {int(z['t'])}, $N$ = {x.size}", loc="left", fontsize=7)
    panel_label(ab, "b", x=-0.03, y=1.03)
    cax = ab.inset_axes([0.0, -0.075, 0.25, 0.03])
    cb = fig.colorbar(sc, cax=cax, orientation="horizontal")
    cb.set_label(r"mean $s$ in cell (size: mice in cell)", fontsize=6, loc="left"); cb.ax.tick_params(labelsize=5.5, width=0.5)
    cb.outline.set_linewidth(0.4)
    hs = [ab.scatter([], [], s=size_of(v), c="white", edgecolors=INK, linewidths=0.4) for v in (4, mc, 48)]
    ab.legend(hs, ["4", f"{mc} = $m_c$", "48"], loc="upper right", bbox_to_anchor=(1.01, -0.02),
              fontsize=5.5, ncol=3, handletextpad=0.1, columnspacing=0.4, borderpad=0.1)
    savefig(fig, "fig_scheme")


# ============================================================================= fig:timecourse
# Calhoun (1973), los mismos valores que equipo/fisico_estadistico/em_figs.py (Tabla S2 del suplemento de PRE):
# (día, N). Pico: día 560, 2200 ratones. Último nacimiento sobreviviente ~día 600; última concepción día 920.
CALHOUN_N = [(0, 8), (315, 620), (560, 2200), (736, 2056), (1444, 122), (1588, 27)]
CAL_TPK, CAL_NPK = 560.0, 2200.0
CAL_LAST_YOUNG, CAL_LAST_CONC = 600.0, 920.0


def fig_timecourse():
    d = PROD / "confirm/ref"
    df = eval_ens(d)
    runs, meta = load_ensemble(d)
    X = np.linspace(0, 4.6, 461)
    YN, YB, YS = [], [], []
    for (S, summ), (_, r) in zip(runs, df.iterrows()):
        t, N = S["t"], S["N"]
        tpk, npk = float(r["t_pk"]), float(r["N_pk"])
        b = OA.centered_ma(S["births"])         # media móvil centrada de 5 semanas (la del evaluador)
        bmax = b.max()
        xs = t / tpk
        alive = N > 0
        YN.append(np.interp(X, xs, N / npk, right=0.0))
        YB.append(np.interp(X, xs, b / bmax, right=0.0))
        sa = np.where(alive, S["S_adult"], np.nan)
        ys = np.interp(X, xs, np.nan_to_num(sa, nan=-1.0), right=-1.0)
        ys[ys < 0] = np.nan
        YS.append(ys)
    YN, YB, YS = map(np.array, (YN, YB, YS))
    # s de adultos: sólo donde vive al menos la mitad de las corridas
    alive_frac = np.mean(np.isfinite(YS), axis=0)
    calx = np.array([c[0] for c in CALHOUN_N]) / CAL_TPK
    caly = np.array([c[1] for c in CALHOUN_N]) / CAL_NPK
    R = rates(df)
    NUM["timecourse"] = dict(ensemble=str(d.relative_to(REPO)), n=len(df), base_seed=meta["base_seed"],
                             med=R["med"], t_end_over_tpk_med=float(np.median((df.t_end + 1) / df.t_pk)),
                             tB99_over_tpk_med=float(np.median(df.t_B99 / df.t_pk)),
                             calhoun_last_young_over_tpk=CAL_LAST_YOUNG / CAL_TPK,
                             calhoun_last_conc_over_tpk=CAL_LAST_CONC / CAL_TPK,
                             sbar_adult_at_peak_med=float(np.nanmedian(YS[:, 100])))
    fig, ax = plt.subplots(1, 3, figsize=(TW, 1.95), constrained_layout=True)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(YN), 6, replace=False)
    for k, (a, Y, ylab) in enumerate(zip(ax, (YN, YB, YS), (r"population $N/N_{\rm pk}$",
                                                           "births per week / maximum",
                                                           r"mean state of adults $\bar s$"))):
        m = np.ones_like(X, bool) if k < 2 else alive_frac >= 0.5
        for i in pick:
            a.plot(X[m], Y[i][m], color="#8c8c8c", lw=0.4, alpha=0.8, zorder=3)
        q = np.nanpercentile(Y[:, m], [5, 25, 50, 75, 95], axis=0)
        a.fill_between(X[m], q[0], q[4], color="#cfe0f5", lw=0, zorder=0, label="90 % band")
        a.fill_between(X[m], q[1], q[3], color="#84b9f3", lw=0, zorder=0, label="50 % band")
        a.plot(X[m], q[2], color=C1, lw=1.5, zorder=4, label="median")
        a.axvline(1, color=INK2, lw=0.5, ls=":")
        a.set_xlabel(r"$t/t_{\rm pk}$"); a.set_ylabel(ylab)
        a.set_xlim(0, 4.6)
        panel_label(a, "abc"[k], x=-0.2, y=1.0)
    ax[0].plot(calx, caly, "s", ms=4, mfc="white", mec=INK, mew=0.9, zorder=5, clip_on=False, label="Universe 25")
    ax[0].set_ylim(0, 1.08)
    ax[1].set_ylim(0, 1.15)
    for xv, mk, lab in ((CAL_LAST_YOUNG / CAL_TPK, "v", "last surviving young"),
                        (CAL_LAST_CONC / CAL_TPK, "^", "last conception")):
        ax[1].plot([xv], [1.07], mk, ms=4.2, mfc="white" if mk == "^" else INK, mec=INK, mew=0.8, zorder=4,
                   label=lab)
    ax[2].set_ylim(0, 1.02)
    h, l = ax[0].get_legend_handles_labels()
    ax[0].legend(h[::-1], l[::-1], loc="upper right", handlelength=1.2, fontsize=5.8)
    ax[1].legend(*[x[-2:] for x in ax[1].get_legend_handles_labels()], title="Universe 25", title_fontsize=5.8, loc="center right", handlelength=1.0,
                 fontsize=5.8)
    savefig(fig, "fig_timecourse")


# ============================================================================= fig:necessity
ARMS = [("Full model", "confirm/ref"),
        ("No crowding damage", "confirm/rm_damage"),
        ("Conception\nindependent of state", "confirm/rm_stateconc"),
        ("Short life", "confirm/rm_longlife"),
        ("No attraction", "confirm/rm_alpha"),
        ("Random movement", "confirm/null_randmove")]


SHORT = {"O4": "Peak\nbelow\ncapacity", "O5": "Abrupt\nend of\nbirths", "O6": "Decline\nwithout\nrebound",
         "O7": "Extinction", "A1": "No\nplateau at\ncapacity", "A2": "No\nrenewed\nbreeding",
         "A3": "No\nlate\nslowdown", "A4": "No\ncollapse\nby social\ndeaths", "O8": "Long\ndecline",
         "O9": "Old, mostly\nfemale\nsurvivors", "ESS": "All\nessential\npatterns"}


def fig_necessity():
    cols = ESS + ANTI + DES + ["ESS"]
    R = {lab: rates(eval_ens(PROD / p)) for lab, p in ARMS}
    base = R[ARMS[0][0]]
    lost = {}
    for lab, _ in ARMS[1:]:
        for c in cols:
            t, b = R[lab][c], base[c]
            d, lo, hi = newcombe(b["k"], b["n"], t["k"], t["n"])
            lost[(lab, c)] = bool(t["hi"] < 0.8 and lo > 0)
    NUM["necessity"] = {lab.replace("\n", " "): dict(path=p, n=R[lab]["ESS"]["n"],
                        n_truncated=R[lab]["n_truncated"], rho_min=R[lab]["rho_min"], joint=R[lab]["joint"],
                        rates={c: R[lab][c] for c in cols + ["P_ext"]}, med=R[lab]["med"],
                        lost=[c for c in cols if lost.get((lab, c), False)]) for lab, p in ARMS}
    meta = json.load(open(PROD / "confirm/ref/meta.json"))
    NUM["necessity_cap"] = dict(max_pop=meta["params"]["max_pop"],
                                K_gamma=meta["params"]["m_c"] * meta["params"]["grid_size"] ** 2,
                                cap_over_K=meta["params"]["max_pop"] / (meta["params"]["m_c"] *
                                                                        meta["params"]["grid_size"] ** 2))
    nr, nc = len(ARMS), len(cols)
    fig, ax = plt.subplots(figsize=(TW, 2.9))
    fig.subplots_adjust(left=0.175, right=0.998, top=0.84, bottom=0.03)
    M = np.array([[R[lab][c]["f"] for c in cols] for lab, _ in ARMS])
    xs = np.arange(nc, dtype=float)
    xs[len(ESS) + len(ANTI):] += 0.25           # separación esenciales | deseables
    xs[-1] += 0.25                              # separación | todos los esenciales
    for i in range(nr):
        for j, c in enumerate(cols):
            f = M[i, j]
            ax.add_patch(Rectangle((xs[j] - 0.48, i - 0.47), 0.96, 0.94, color=SEQ(f), lw=0))
            t = R[ARMS[i][0]][c]
            tc = "white" if f > 0.55 else INK
            ax.text(xs[j], i - 0.12, f"{f:.2f}", ha="center", va="center", fontsize=6.3, color=tc,
                    fontweight="bold" if lost.get((ARMS[i][0], c)) else "normal")
            ax.text(xs[j], i + 0.22, f"{max(t['lo'], 0):.2f}–{min(t['hi'], 1):.2f}", ha="center", va="center", fontsize=4.6,
                    color=tc)
            if lost.get((ARMS[i][0], c)):
                ax.add_patch(Rectangle((xs[j] - 0.44, i - 0.43), 0.88, 0.86, fill=False, ec=C2, lw=1.3,
                                       ls="-"))
    ax.set_xlim(-0.55, xs[-1] + 0.55); ax.set_ylim(nr - 0.5, -0.5)
    ax.set_yticks(range(nr), [lab for lab, _ in ARMS], fontsize=6.0, linespacing=1.0)
    ax.xaxis.tick_top()
    ax.set_xticks(xs, [SHORT[c] for c in cols], fontsize=5.3, linespacing=1.0)
    ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for xx, lab in (((xs[0] + xs[len(ESS) + len(ANTI) - 1]) / 2, "essential"),
                    ((xs[len(ESS) + len(ANTI)] + xs[-2]) / 2, "desirable")):
        ax.text(xx, nr - 0.5 + 0.02, lab, ha="center", va="top", fontsize=6, color=INK2, style="italic")
    ax.set_ylim(nr - 0.5 + 0.3, -0.5)
    savefig(fig, "fig_necessity")


# ============================================================================= fig:alpha (barrido de α)
ALPHAS = [0, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 16, 24]


def fig_alpha():
    sc = json.load(open(OUT / "alpha_scales.json"))
    A = ALPHAS
    R = {a: rates(eval_ens(PROD / f"alpha/a{a:g}")) for a in A}
    x = np.arange(len(A))

    def ser(key):
        t = [R[a]["P_ext" if key == "Pext" else key] for a in A]
        return (np.array([s["f"] for s in t]), np.array([s["lo"] for s in t]), np.array([s["hi"] for s in t]))

    fig, ax = plt.subplots(1, 3, figsize=(TW, 2.4), constrained_layout=True)
    sty = {"Pext": ("Extinction", INK, "o", "-", "white"),
           "O4": (NAMES["O4"], C1, "s", "-", C1),
           "O6": (NAMES["O6"], C3, "D", "-", C3),
           "O5": (NAMES["O5"], C2, "^", "-", C2),
           "ESS": (NAMES["ESS"], INK, "o", "--", INK)}
    for k in ["Pext", "O4", "O6", "O5", "ESS"]:
        f, lo, hi = ser(k)
        lab, col, mk, ls, mfc = sty[k]
        ax[0].errorbar(x + {"Pext": -0.12, "O4": -0.06, "O6": 0, "O5": 0.06, "ESS": 0.12}[k], f,
                       yerr=[np.clip(f - lo, 0, None), np.clip(hi - f, 0, None)], color=col, lw=1.0, ls=ls,
                       marker=mk, ms=3, mfc=mfc, mec=col, mew=0.7, elinewidth=0.6, capsize=0, label=lab)
    ax[0].axhline(0.8, color=INK2, lw=0.5, ls=":")
    ax[0].set_ylabel("pass rate (95 % Wilson)"); ax[0].set_ylim(-0.03, 1.05)
    rho = [R[a]["med"]["rho"] for a in A]
    f0 = [R[a]["med"]["f0"] for a in A]
    ax[1].plot(x, rho, marker="s", color=C1, ms=3, label=r"peak $N_{\rm pk}/K_\gamma$")
    ax[1].plot(x, f0, marker="o", color=C2, ms=3, mfc="white", ls="--", label=r"empty cells at $t_{\rm pk}$")
    ax[1].set_ylabel("median over runs"); ax[1].set_ylim(-0.03, 1.6)
    ax[1].text(len(A) - 1, 0.2, r"peak $N_{\rm pk}/K_\gamma$", ha="right", va="bottom", fontsize=6, color=INK)
    ax[1].text(len(A) - 1, 0.93, r"empty cells at $t_{\rm pk}$", ha="right", va="bottom", fontsize=6, color=INK)
    r = [sc[f"{a:g}"]["ratio"] for a in A]
    D = [sc[f"{a:g}"]["D_eff"] for a in A]
    ax[2].semilogy(x, r, marker="o", color=INK, ms=3)
    ax[2].set_ylim(10, 600)
    for xi, ri, di in zip(x, r, D):
        if np.isfinite(ri):
            ax[2].annotate(f"{di:.2f}", (xi, ri), textcoords="offset points", xytext=(0, 4), ha="center",
                           fontsize=5.2, color=INK2, rotation=90, va="bottom")
    ax[2].set_ylabel(r"mixing time / deterioration time", fontsize=6.8)
    ax[2].text(0.02, 0.97, r"labels: $D_{\rm eff}$ (cells$^2$/week)", transform=ax[2].transAxes, fontsize=5.8,
               color=INK2, va="top")
    for k, a_ in enumerate(ax):
        a_.set_xticks(x, [f"{a:g}".replace("0.", ".") for a in A], fontsize=5.6)
        a_.set_xlabel(r"attraction $\alpha$ (non-linear axis)" if k == 1 else r"attraction $\alpha$")
        a_.axvline(x[A.index(12)], color=INK2, lw=0.6, ls="-", alpha=0.6, zorder=0)
        panel_label(a_, "abc"[k], x=-0.18, y=1.0)
    h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncol=3, fontsize=6, handlelength=2.2, columnspacing=1.2)
    NUM["alpha"] = {f"{a:g}": dict(n=R[a]["ESS"]["n"], rho=R[a]["med"]["rho"], f0=R[a]["med"]["f0"],
                                   t_pk=R[a]["med"]["t_pk"], T_ext=R[a]["med"]["T_ext"],
                                   O4=R[a]["O4"]["f"], O5=R[a]["O5"]["f"], O6=R[a]["O6"]["f"], ESS=R[a]["ESS"]["f"],
                                   P_ext=R[a]["P_ext"]["f"], joint=R[a]["joint"],
                                   D_eff=sc[f"{a:g}"]["D_eff"], ratio=sc[f"{a:g}"]["ratio"],
                                   t_det=sc[f"{a:g}"]["t_det"]) for a in A}
    rr = [v["ratio"] for v in NUM["alpha"].values()]
    NUM["alpha_summary"] = dict(D_eff_alpha0=sc["0"]["D_eff"], D_eff_alpha12=sc["12"]["D_eff"],
                                D_eff_drop_frac=1 - sc["12"]["D_eff"] / sc["0"]["D_eff"],
                                ratio_min=min(rr), ratio_max=max(rr),
                                O5_alpha2=R[2]["O5"]["f"], O5_alpha4=R[4]["O5"]["f"],
                                plateau_ge6_rho=[R[a]["med"]["rho"] for a in A if a >= 6],
                                plateau_ge6_f0=[R[a]["med"]["f0"] for a in A if a >= 6])
    savefig(fig, "fig_alpha_sweep")


# ============================================================================= fig:robustness
GAMMA = 0.15


def fig_robustness():
    panels = []
    # (a) pasos de movimiento por semana (E2)
    panels.append(dict(title="movement steps per week", xl="steps per week", ref=1, prelim=False,
                       pts=[(k, PROD / f"mobil/ms{k}") for k in (1, 2, 4, 7)], note="n = 200"))
    # (b) r/γ (E4; r = 0.001 es el ensamble alpha/a12, como en el plan)
    panels.append(dict(title=r"recovery rate $r/\gamma$", xl=r"$r/\gamma$", ref=0.001 / GAMMA, prelim=False,
                       log=True,
                       pts=[(r / GAMMA, PROD / (f"rec/r{r:g}" if r != 0.001 else "alpha/a12"))
                            for r in (0.001, 0.003, 0.01, 0.02, 0.05, 0.15)],
                       note="n = 100"))
    # (c) herencia materna de s (exploratorio previo al depósito; sin ensamble de producción)
    panels.append(dict(title="maternal inheritance of $s$", xl="inheritance weight", ref=1.0, prelim=False,
                       pts=[(w, V3 / f"a3_herencia/{n}") for w, n in ((0, "iw0"), (0.5, "iw0.5"), (1, "base_iw1"))],
                       note="n = 200"))
    # (d) mortalidad de fondo (E1)
    panels.append(dict(title=r"background mortality $\mu_{\rm bg}$", xl=r"$\mu_{\rm bg}$ ($10^{-3}$ per week)",
                       ref=3, prelim=False,
                       pts=[(0, PROD / "demog/mu0"), (1, PROD / "demog/mu0.001"), (3, PROD / "demog/ref"),
                            (8, PROD / "demog/mu0.008")],
                       note="n = 200"))
    # (e) gestación y edades iniciales (E1)
    panels.append(dict(title="gestation and initial ages", xl="", ref=1, prelim=False, cat=True,
                       pts=[("2 wk", PROD / "demog/gest2"), ("3 wk", PROD / "demog/ref"),
                            ("4 wk", PROD / "demog/gest4"), ("sync.\nages", PROD / "demog/ic_sync")],
                       note="n = 200"))
    # (f) tamaño de la arena a densidad fija (E5)
    panels.append(dict(title="arena size (fixed density)", xl="$L$", ref=30, prelim=False,
                       pts=[(15, PROD / "size/L15"), (30, PROD / "size/L30"), (60, PROD / "size/L60")],
                       note="n = 60"))

    fig, axs = plt.subplots(2, 3, figsize=(TW, 3.55), constrained_layout=True)
    NUM["robustness"] = {}
    for k, (P, a) in enumerate(zip(panels, axs.ravel())):
        rows = []
        xs, E, X = [], [], []
        for j, (xv, d) in enumerate(P["pts"]):
            R = rates(eval_ens(d))
            xs.append(j if P.get("cat") else xv); E.append(R["ESS"]); X.append(R["P_ext"])
            rows.append(dict(x=xv if not P.get("cat") else xv.replace("\n", " "), path=str(d.relative_to(REPO)),
                             n=R["ESS"]["n"], ESS=R["ESS"], P_ext=R["P_ext"], O5=R["O5"], A2=R["A2"],
                             O6=R["O6"], joint=R["joint"], n_truncated=R["n_truncated"], med=R["med"]))
        xs = np.array(xs, float)
        for ser, col, mk, ls, lab in ((E, INK, "o", "-", NAMES["ESS"].lower()),
                                      (X, C1, "s", "--", "extinction")):
            f = np.array([s["f"] for s in ser]); lo = np.array([s["lo"] for s in ser])
            hi = np.array([s["hi"] for s in ser])
            a.errorbar(xs, f, yerr=[np.clip(f - lo, 0, None), np.clip(hi - f, 0, None)], color=col, marker=mk,
                       ms=3.2, ls=ls, lw=0.9,
                       mfc=col, mec=col, mew=0.8, elinewidth=0.6, capsize=0, label=lab)
        NUM["robustness"][P["title"]] = rows
        if P.get("cat"):
            a.set_xticks(range(len(P["pts"])), [p[0] for p in P["pts"]])
            a.set_xlim(-0.5, len(P["pts"]) - 0.5)
            a.axvline(P["ref"], color=INK2, lw=0.6, alpha=0.6, zorder=0)
        else:
            a.axvline(P["ref"], color=INK2, lw=0.6, alpha=0.6, zorder=0)
            if P.get("log"):
                a.set_xscale("log")
        a.axhline(0.8, color=INK2, lw=0.5, ls=":")
        a.set_ylim(-0.03, 1.05)
        a.set_xlabel(P["xl"])
        if k % 3 == 0:
            a.set_ylabel("fraction of runs")
        a.set_title(P["title"], loc="left", fontsize=7)
        a.text(0.97, 0.45, P["note"], transform=a.transAxes, fontsize=5.5, color=INK2, ha="right",
               style="italic" if P["prelim"] else "normal")
        panel_label(a, "abcdef"[k], x=-0.14, y=1.02)
    axs[0, 0].legend(loc="lower left", fontsize=5.8, handlelength=1.8)
    R0 = rates(eval_ens(PROD / "rec/r0"))
    NUM["robustness_r0"] = dict(path="results_v3/prod_A/rec/r0", n=R0["ESS"]["n"], ESS=R0["ESS"], O5=R0["O5"],
                                P_ext=R0["P_ext"], joint=R0["joint"], med=R0["med"])
    savefig(fig, "fig_robustness")


# ============================================================================= fig:heldout (sólo lectura de O8b)
def fig_heldout():
    rv = json.load(open(PROD / "analysis/reserved_O8b.json"))
    E = rv["ensembles"]
    ref = E["confirm/ref"]
    nu = np.array(ref["nu8b"], float)
    show = [("Full model", "confirm/ref"), ("Short life", "confirm/rm_longlife"),
            ("No attraction", "confirm/rm_alpha"), ("Random movement", "confirm/null_randmove")]
    fig, ax = plt.subplots(1, 2, figsize=(TW, 1.95), constrained_layout=True,
                           gridspec_kw=dict(width_ratios=[1.25, 1]))
    bins = np.arange(0.70, 1.0001, 0.01)
    ax[0].hist(np.clip(nu, bins[0], bins[-1]), bins=bins, color="#84b9f3", ec=C1, lw=0.4)
    ax[0].axvline(0.8, color=INK2, lw=0.7, ls=":")
    ax[0].axvline(0.93, color=C2, lw=1.1)
    ax[0].text(0.8, ax[0].get_ylim()[1] * 0.55, " threshold\n 0.8", fontsize=5.8, color=INK2, va="top")
    ax[0].text(0.93, ax[0].get_ylim()[1] * 0.97, "Universe 25\n0.93 ", fontsize=5.8, color=C2, va="top", ha="right")
    ax[0].set_xlabel(r"$N(1.31\,t_{\rm pk})/N_{\rm pk}$, full model")
    ax[0].set_ylabel("runs")
    panel_label(ax[0], "a", x=-0.12, y=1.0)
    for i, (lab, key) in enumerate(show):
        v = np.array(E[key]["nu8b"], float)
        q = np.nanpercentile(v, [5, 25, 50, 75, 95])
        ax[1].plot([q[0], q[4]], [i, i], color=INK2, lw=0.8)
        ax[1].plot([q[1], q[3]], [i, i], color=C1, lw=3.2, solid_capstyle="butt")
        ax[1].plot([q[2]], [i], "o", ms=3.2, color="white", mec=INK, mew=0.7)
        ax[1].text(1.01, i, f"{E[key]['k']}/{E[key]['n']}", fontsize=5.6, color=INK2, va="center", ha="left",
                   transform=ax[1].get_yaxis_transform(), clip_on=False)
    ax[1].axvline(0.8, color=INK2, lw=0.7, ls=":")
    ax[1].axvline(0.93, color=C2, lw=1.1)
    ax[1].set_yticks(range(len(show)), [s[0] for s in show], fontsize=6)
    ax[1].set_ylim(len(show) - 0.5, -0.5)
    ax[1].set_xlim(0.70, 1.0)
    ax[1].set_xlabel(r"$N(1.31\,t_{\rm pk})/N_{\rm pk}$")
    ax[1].tick_params(axis="y", length=0)
    panel_label(ax[1], "b", x=-0.02, y=1.0)
    NUM["heldout"] = dict(source="results_v3/prod_A/analysis/reserved_O8b.json (sólo lectura)",
                          H3=rv["H3"], ref=dict(k=ref["k"], n=ref["n"], wilson=ref["wilson"], k_marg=ref["k_marg"],
                                                k_na=ref["k_na"], median=float(np.nanmedian(nu)),
                                                q05_q95=np.nanpercentile(nu, [5, 95]).tolist(),
                                                frac_ge_093=float(np.mean(nu >= 0.93)), min=float(np.nanmin(nu))),
                          others={k: dict(k=E[k]["k"], n=E[k]["n"], rate=E[k]["rate"], k_na=E[k]["k_na"],
                                          median=E[k]["nu8b_q"][2]) for k in E})
    savefig(fig, "fig_heldout")


# ============================================================================= números de texto
def text_numbers():
    """Números del texto que no salen de las figuras: tiempo de duplicación sin daño (γ = 0, confirm/rm_damage,
    mismo método que a12b_p0.py: pendiente OLS de ln N entre 2 N0 y 8 N0 por réplica, media, bootstrap 4000)."""
    runs, meta = load_ensemble(PROD / "confirm/rm_damage")
    rs = []
    for S, _ in runs:
        t, N = S["t"], S["N"]
        N0 = N[0]
        a = np.flatnonzero(N >= 2 * N0); b = np.flatnonzero(N >= 8 * N0)
        if a.size and b.size:
            m = (t >= t[a[0]]) & (t <= t[b[0]]) & (N > 0)
            if m.sum() >= 4:
                rs.append(np.polyfit(t[m], np.log(N[m]), 1)[0])
    rs = np.array(rs)
    rng = np.random.default_rng(0)
    bs = np.array([rng.choice(rs, rs.size).mean() for _ in range(4000)])
    td = lambda v: 7 * math.log(2) / v  # noqa: E731
    lo, hi = np.percentile(bs, [2.5, 97.5])
    NUM["doubling_gamma0"] = dict(ensemble="results_v3/prod_A/confirm/rm_damage", n=int(rs.size),
                                  base_seed=meta["base_seed"], Td_days=td(rs.mean()), Td_lo=td(hi), Td_hi=td(lo))
    df = eval_ens(PROD / "confirm/ref")
    NUM["ref_extra"] = dict(O9=rates(df)["O9"], O8=rates(df)["O8"])


# ============================================================================= robustez (E1, E2, E4, E5, E6) y Morris
ROBUST = {"E1_demog": ["demog/ref", "demog/mu0", "demog/mu0.001", "demog/mu0.008", "demog/gest2", "demog/gest4",
                       "demog/ic_sync"],
          "E2_mobil": ["mobil/ms1", "mobil/ms2", "mobil/ms4", "mobil/ms7"],
          "E4_rec": ["rec/r0", "alpha/a12", "rec/r0.003", "rec/r0.01", "rec/r0.02", "rec/r0.05", "rec/r0.15"],
          "E5_size": ["size/L15", "size/L30", "size/L60"],
          "E6_found": ["founders/founders8"]}
MORRIS_OUT = {"pass_frac": "fraction of runs with status pass", "O5": "O5 rate", "P_ext": "P_ext",
              "rho": "mean N_pk/K_gamma"}


def morris():
    des = json.load(open(REPO / "equipo/fisico_estadistico/specs/prod_A/morris_design.json"))
    fac = des["factors"]
    Y = {}
    pts = {}
    for ti, tr in enumerate(des["trajectories"]):
        for pi, x in enumerate(tr["points"]):
            d = PROD / f"morris/t{ti:02d}p{pi}"
            df = eval_ens(d)
            Y[(ti, pi)] = dict(pass_frac=float((df["run_status"] == "pass").mean()),
                               O5=float((df["O5"] == OA.PASS).mean()),
                               P_ext=float((df["O7"] == OA.PASS).mean()),
                               rho=float(np.nanmean(df["rho"])), n=len(df))
            pts[(ti, pi)] = np.array(x, float)
    EE = {o: {f: [] for f in fac} for o in MORRIS_OUT}
    for ti, tr in enumerate(des["trajectories"]):
        for pi in range(len(tr["points"]) - 1):
            dx = pts[(ti, pi + 1)] - pts[(ti, pi)]
            j = int(np.flatnonzero(np.abs(dx) > 1e-9)[0])
            assert np.sum(np.abs(dx) > 1e-9) == 1
            for o in MORRIS_OUT:
                EE[o][fac[j]].append((Y[(ti, pi + 1)][o] - Y[(ti, pi)][o]) / dx[j])
    out = {}
    for o in MORRIS_OUT:
        out[o] = {f: dict(mu=float(np.mean(v)), mu_star=float(np.mean(np.abs(v))), sigma=float(np.std(v, ddof=1)),
                          r=len(v)) for f, v in EE[o].items()}
        out[o] = dict(sorted(out[o].items(), key=lambda kv: -kv[1]["mu_star"]))
    pf = np.array([y["pass_frac"] for y in Y.values()])
    return dict(design="equipo/fisico_estadistico/specs/prod_A/morris_design.json", factors=fac,
                n_points=len(Y), reps=int(np.median([y["n"] for y in Y.values()])),
                n_traj=len(des["trajectories"]), delta=des["delta"],
                note="EE en coordenadas unitarias del diseño (Δ = ±2/3); salidas por punto sobre 10 réplicas",
                outputs=MORRIS_OUT, effects=out,
                calhoun_like_fraction=float(np.mean(pf >= 0.8)), n_calhoun_like=int(np.sum(pf >= 0.8)),
                pass_frac_quantiles=np.percentile(pf, [10, 25, 50, 75, 90]).tolist())


def summary():
    res = {"evaluator_sha256": SHA, "joint_rule": "OA.aggregate_A: los 8 esenciales con Wilson inferior >= 0.8 y "
                                                  "P_ext >= 0.9", "robustness": {}}
    for st, arms in ROBUST.items():
        res["robustness"][st] = {}
        for arm in arms:
            df = eval_ens(PROD / arm)
            R = rates(df)
            res["robustness"][st][arm] = dict(
                n=R["ESS"]["n"], joint=R["joint"], P_ext=R["P_ext"]["f"], n_truncated=R["n_truncated"],
                run_pass=dict(f=R["ESS"]["f"], lo=R["ESS"]["lo"], hi=R["ESS"]["hi"]),
                essentials={c: dict(k=R[c]["k"], f=R[c]["f"], lo=R[c]["lo"], hi=R[c]["hi"], ok=R["essential_ok"][c])
                            for c in ESS + ANTI},
                desirable={c: dict(f=R[c]["f"], lo=R[c]["lo"], hi=R[c]["hi"]) for c in DES},
                med=R["med"])
    res["morris"] = morris()
    json.dump(res, open(SUMF, "w"), indent=1, default=float)
    NUM["summary_file"] = str(SUMF.relative_to(REPO))
    print("->", SUMF)


FIGFUN = dict(scheme=fig_scheme, timecourse=fig_timecourse, necessity=fig_necessity, alpha=fig_alpha,
              robustness=fig_robustness, heldout=fig_heldout, text=text_numbers, summary=summary)

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["snapshot"]:
        run_snapshot()
        sys.exit()
    if not args and NUMF.exists():
        NUMF.unlink()            # corrida completa: el JSON se reescribe sin números preliminares viejos
    for name in (args or list(FIGFUN)):
        FIGFUN[name]()
    save_num()
