"""Certificado de extinción (Teorema B.2 de appendix_extinction_time.tex) sobre las corridas de sim_snap.py.

Para cada semana t calcula, a partir del estado X_t:
  Psi(X_t)   = cota de P(alguna concepción después de t | F_t)       (Lema B.3, vale para todo r >= 0)
  Lam_U(X_t) = cota de P(algún ratón de X_t o de sus camadas en curso vive al final de t+U | F_t)
y el tiempo de parada tau_eps = inf{t : Psi(X_t) <= eps/2}, U_eps = min{U : Lam_U(X_tau) <= eps/2},
T_cert = tau_eps + U_eps, que satisface P(T_ext > T_cert) <= eps (Teorema B.4)."""
import sys, glob, json
import numpy as np

P0, Q, G0, AMIN, AREP, AMAX, K, MU = 0.105, 0.8, 3, 6, 80, 120.0, 0.15, 0.003
XI_BAR = float(np.dot([3, 4, 5, 6, 7, 8, 9, 10], [0.03, 0.07, 0.15, 0.25, 0.23, 0.15, 0.08, 0.04]))
AG = np.arange(0, 700)
h = 1.0 / (1.0 + np.exp(-K * (AG - AMAX)))
pdeath = 1.0 - (1.0 - h) * (1.0 - MU)
S = np.concatenate([[1.0], np.cumprod(1.0 - pdeath[1:])])        # S[a] = prod_{b=1}^a (1-p(b))
UMAX = AREP + G0 + 2                                              # más allá no hay hembras elegibles


def psi(s, age, male, gest, gL, r):
    """Cota (Lema B.3) de la probabilidad de que haya al menos una concepción después de t."""
    u = np.arange(1, UMAX + 1)[:, None]                            # (U,1)
    f = ~male
    sf, af, gf, Lf = s[f].astype(float), age[f].astype(float), gest[f].astype(float), gL[f].astype(float)
    sm, am = s[male].astype(float), age[male].astype(float)
    sig = np.minimum(1.0, sf[None, :] + r * u)                     # (U,F) cota del estado del linaje
    el = ((af[None, :] + u - 1) >= AMIN) & ((af[None, :] + u - 1) <= AREP)
    preg = gf > 0
    dag = np.where(preg[None, :] & ((u - gf[None, :]) >= AMIN) & ((u - gf[None, :]) <= AREP),
                   Q * Lf[None, :] / 2.0, 0.0)                     # hijas esperadas elegibles de camadas en curso
    femterm = (sig * (el + dag)).sum(axis=1)                       # (U,)
    elm = ((am[None, :] + u - 1) >= AMIN) & ((am[None, :] + u - 1) <= AREP)
    m1 = np.where(elm, sm[None, :], -1.0).max(axis=1) if sm.size else np.full(UMAX, -1.0)
    m2 = np.where(dag > 0, sf[None, :], -1.0).max(axis=1) if sf.size else np.full(UMAX, -1.0)  # hijos de camadas en curso
    mx = np.maximum(m1, m2)
    sbar = np.where(mx >= 0, np.minimum(1.0, mx + r * u[:, 0]), 0.0)
    return P0 * float((sbar * femterm).sum())


def lam(age, gest, gL, U):
    a = age.astype(int)
    v = (S[a + U] / S[a]).sum()
    pg = gest > 0
    if pg.any():
        v += (Q * gL[pg] * S[np.maximum(U - gest[pg].astype(int) + 1, 0)]).sum()
    return float(v)


def u_eps(age, gest, gL, eps):
    for U in range(0, 400):
        if lam(age, gest, gL, U) <= eps / 2:
            return U
    return np.inf


def u_formula(N, eps):
    """U de la forma cerrada (Cor. B.5): a_max + g0 + ceil(sqrt((2/k) ln+(2 N S(a_max)/eps)))."""
    x = 2 * N * S[int(AMAX)] / eps
    return AMAX + G0 + int(np.ceil(np.sqrt((2 / K) * max(np.log(x), 0.0))))


def analyse(fn, r, eps_list=(0.05, 0.01)):
    d = np.load(fn)
    ts, idx = d['t'], d['idx']
    out = dict(file=fn.split('/')[-1], extinct=bool(d['extinct']), exploded=bool(d['exploded']))
    tser, N, B, C = d['tser'], d['N'], d['births'], d['conceptions']
    out['T_ext'] = int(tser[-1]) if out['extinct'] else None
    out['t_pk'] = int(tser[np.argmax(N)]); out['N_pk'] = int(N.max())
    out['t_last'] = int(tser[B > 0].max()) if (B > 0).any() else 0
    out['t_lastconc'] = int(tser[C > 0].max()) if (C > 0).any() else 0
    out['B_tot'] = int(B.sum())
    res = {e: None for e in eps_list}
    sig0 = None
    psis = []
    for j, t in enumerate(ts):
        a, b = idx[j], idx[j + 1]
        s, age, male, gest, gL = d['s'][a:b], d['age'][a:b], d['male'][a:b], d['gest'][a:b], d['gestL'][a:b]
        if b == a:
            break
        ps = psi(s, age, male, gest, gL, r)
        psis.append((int(t), ps))
        if sig0 is None and ps == 0.0:
            sig0 = int(t)
        for e in eps_list:
            if res[e] is None and ps <= e / 2:
                U = u_eps(age, gest, gL, e)
                Nprime = (b - a) + float((Q * gL[gest > 0]).sum())
                res[e] = dict(tau=int(t), U=int(U), T_cert=int(t + U), U_formula=u_formula(Nprime, e),
                              N_tau=int(b - a), lastconc_after_tau=bool(out['t_lastconc'] > t))
        if all(res[e] is not None for e in eps_list) and sig0 is not None:
            break
    out['sigma_psi0'] = sig0
    out['cert'] = {str(e): res[e] for e in eps_list}
    out['psi_series'] = psis
    return out


if __name__ == '__main__':
    d, r, outjson = sys.argv[1], float(sys.argv[2]), sys.argv[3]
    R = [analyse(fn, r) for fn in sorted(glob.glob(d + '/*.npz'))]
    json.dump(R, open(outjson, 'w'))
    print(len(R), 'corridas analizadas')
