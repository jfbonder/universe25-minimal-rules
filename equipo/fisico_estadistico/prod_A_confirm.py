"""Análisis confirmatorio del paper A (docs/analysis_plan_A.md, §5 y §8). Sólo lee corridas; no simula.

  python prod_A_confirm.py [--dir results_v3/prod_A] [--alias ref=base_n200,...]          -> H1, H2, nulos
  python prod_A_confirm.py --reserved                                                    -> además H3 (UNA vez)

Evaluador: u25.objectives_A (SHA-256 verificado al cargar). H1: criterio conjunto del evaluador sobre `ref`.
H2: cada brazo de remoción pierde >= 1 esencial (cota superior de Wilson < 0,8 y IC de Newcombe de ref - brazo
que excluye 0); para rm_alpha el esencial es O4. H3: O8b en `ref`, cota inferior de Wilson >= 0,8. Holm como
sensibilidad (p de la prueba de score unilateral; IUT dentro de cada hipótesis), nivel de familia 0,025.
La opción --reserved se niega a correr si ya existe su salida (O8b se calcula una sola vez).
"""
from __future__ import annotations
import argparse, glob, hashlib, json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import a12b_runner as R  # noqa: E402
from u25.params import Params  # noqa: E402
import u25.objectives_A as OA  # noqa: E402

EVAL_SHA = "0bb097c205f20ceef6fe64f006f32bf283adfb94843a8eb9c02314ebdc1e639a"
ESS = OA.ESSENTIAL_A + OA.ANTI_A
REMOVAL = {"rm_damage": None, "rm_stateconc": None, "rm_longlife": None, "rm_alpha": ["O4"]}
NULLS = ["rm_damage", "rm_alpha", "rm_longlife", "null_randmove"]
THR, LEVEL = 0.8, 0.025


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def load(d):
    runs, meta = R.load_ensemble(d)
    p = Params.from_dict(meta["params"])
    return [(pd.DataFrame(S), sm) for S, sm in runs], p, meta


def newcombe(k1, n1, k2, n2, z=1.959964):
    """IC 95 % de p1 - p2 (híbrido de score de Newcombe, método 10)."""
    l1, u1 = OA.wilson(k1, n1, z)
    l2, u2 = OA.wilson(k2, n2, z)
    p1, p2 = k1 / n1, k2 / n2
    d = p1 - p2
    return d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def p_above(k, n, thr=THR):      # H0: pi <= thr (unilateral, score)
    return float(norm.sf((k / n - thr) / math.sqrt(thr * (1 - thr) / n)))


def p_below(k, n, thr=THR):      # H0: pi >= thr
    return float(norm.cdf((k / n - thr) / math.sqrt(thr * (1 - thr) / n)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results_v3/prod_A")
    ap.add_argument("--alias", default="")
    ap.add_argument("--reserved", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ev = Path(OA.__file__)
    if sha(ev) != EVAL_SHA:
        sys.exit(f"SHA-256 del evaluador distinto de {EVAL_SHA}: registrar un desvío antes de seguir")
    base = R.REPO / a.dir
    conf = base / "confirm"
    alias = dict(x.split("=") for x in a.alias.split(",") if x)
    out_dir = Path(a.out) if a.out else base / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    agg = {}
    for arm in ["ref"] + list(REMOVAL) + ["null_randmove"]:
        d = conf / alias.get(arm, arm)
        if not (d / "meta.json").exists():
            print("falta", d); continue
        runs, p, meta = load(d)
        per_run, ag = OA.evaluate_ensemble_A(runs, p)
        ag["n_truncated"] = int(sum(bool(sm.get("exploded", False)) for _, sm in runs))
        agg[arm] = ag
    ref = agg["ref"]; n0 = ref["n"]
    res = {"evaluator_sha256": EVAL_SHA, "H1": {}, "H2": {}, "nulls": {}}
    # H1
    comp = {c: dict(k=ref["criteria"][c]["k"], n=n0, rate=ref["criteria"][c]["rate"],
                    wilson=[ref["criteria"][c]["wilson_lo"], ref["criteria"][c]["wilson_hi"]],
                    p=p_above(ref["criteria"][c]["k"], n0)) for c in ESS}
    res["H1"] = dict(components=comp, P_ext=ref["P_ext"], holds=bool(ref["joint"]),
                     p_iut=max(v["p"] for v in comp.values()))
    # H2
    pj = []
    for arm, only in REMOVAL.items():
        if arm not in agg:
            continue
        A = agg[arm]; lost = {}; pc = []
        for c in (only or ESS):
            k1, k2, n2 = ref["criteria"][c]["k"], A["criteria"][c]["k"], A["n"]
            lo, hi = newcombe(k1, n0, k2, n2)
            wl, wh = OA.wilson(k2, n2)
            pv = p_below(k2, n2)
            pc.append(pv)
            lost[c] = dict(rate=k2 / n2, wilson=[wl, wh], newcombe_ref_minus_arm=[lo, hi],
                           lost=bool(wh < THR and lo > 0), p=pv)
        ok = any(v["lost"] for v in lost.values())
        res["H2"][arm] = dict(n=A["n"], n_truncated=A["n_truncated"], P_ext=A["P_ext"], eligible=only or ESS,
                              criteria=lost, loses_essential=ok, p=min(pc))
        pj.append(min(pc))
    res["H2"]["holds"] = bool(len(pj) == 4 and all(res["H2"][a]["loses_essential"] for a in REMOVAL))
    res["H2"]["p_iut"] = max(pj) if pj else float("nan")
    # nulos y regla de genérico (f >= 0,8 en >= 2 nulos), sobre esenciales y deseables
    for c in ESS + OA.DESIRABLE_A:
        f = {nl: agg[nl]["criteria"][c]["rate"] for nl in NULLS if nl in agg}
        res["nulls"][c] = dict(rates=f, generic=bool(sum(v >= THR for v in f.values()) >= 2))
    json.dump(res, open(out_dir / "confirm_H1_H2.json", "w"), indent=1, default=float)
    print(json.dumps({"H1": res["H1"]["holds"], "H2": res["H2"]["holds"],
                      "H2_arms": {k: v["loses_essential"] for k, v in res["H2"].items() if isinstance(v, dict)}}))

    if not a.reserved:
        return
    fo = out_dir / "reserved_O8b.json"
    if fo.exists():
        sys.exit(f"{fo} ya existe: O8b se calcula una sola vez")
    rr = {}
    groups = [g for g in sorted(glob.glob(str(base / "*"))) if Path(g).name not in ("analysis", "morris")]
    for g in groups:
        for d in sorted(glob.glob(g + "/*/meta.json")):
            d = Path(d).parent
            runs, p, _ = load(d)
            r = [OA.evaluate_reserved_A(S, p) for S, _ in runs]
            k, n = sum(x.status == OA.PASS for x in r), len(r)
            nu = np.array([x.value for x in r], float)
            lo, hi = OA.wilson(k, n)
            rr[f"{Path(g).name}/{d.name}"] = dict(
                k=k, n=n, rate=k / n, wilson=[lo, hi], k_marg=sum(x.status == OA.MARG for x in r),
                k_na=sum(x.status == OA.NA for x in r), nu8b_q=np.nanquantile(nu, [0.1, 0.25, 0.5, 0.75, 0.9]).tolist(),
                nu8b=nu.tolist())
    h3 = rr[f"confirm/{alias.get('ref', 'ref')}"]
    p3 = p_above(h3["k"], h3["n"])
    H3 = dict(holds=bool(h3["wilson"][0] >= THR), p=p3, calhoun=0.93, **{k: h3[k] for k in ("k", "n", "rate", "wilson")})
    # Holm (sensibilidad), nivel de familia LEVEL
    ps = {"H1": res["H1"]["p_iut"], "H2": res["H2"]["p_iut"], "H3": p3}
    holm, stop = {}, False
    for i, (h, pv) in enumerate(sorted(ps.items(), key=lambda kv: kv[1])):
        rej = (not stop) and pv <= LEVEL / (3 - i)
        stop = stop or not rej
        holm[h] = dict(p=pv, threshold=LEVEL / (3 - i), supported=bool(rej))
    json.dump(dict(H3=H3, holm=holm, ensembles=rr), open(fo, "w"), indent=1, default=float)
    print(json.dumps({"H3": H3["holds"], "holm": {k: v["supported"] for k, v in holm.items()}}))


if __name__ == "__main__":
    main()
