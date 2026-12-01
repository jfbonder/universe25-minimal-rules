"""Serie de tamaños a densidad inicial fija (400/900 por celda) con el certificado calculado en línea.
Uso: python sim_cert_online.py <rec> <L> <seed0> <n> <out.jsonl>.  Semillas fuera de 25100-25700."""
import sys, json, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from u25.params import preset
from u25.model import simulate
import certify as C

rec, L, seed0, n, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
assert not any(25100 <= s <= 25700 for s in range(seed0, seed0 + n))
N0 = int(round(400 * L * L / 900)); N0 += N0 % 2
EPS = (0.05, 0.01)
for k in range(n):
    seed = seed0 + k
    st = dict(cert={e: None for e in EPS}, sig0=None)
    def cb(U):
        if st['sig0'] is not None and all(st['cert'][e] is not None for e in EPS):
            return
        if U.N == 0:
            return
        ps = C.psi(U.s, U.age, U.male, U.gest, U.gest_L, rec)
        if st['sig0'] is None and ps == 0.0:
            st['sig0'] = int(U.t)
        for e in EPS:
            if st['cert'][e] is None and ps <= e / 2:
                Ue = C.u_eps(U.age, U.gest, U.gest_L, e)
                Np = U.N + float((C.Q * U.gest_L[U.gest > 0]).sum())
                st['cert'][e] = dict(tau=int(U.t), U=int(Ue), T_cert=int(U.t + Ue), U_formula=C.u_formula(Np, e),
                                     N_tau=int(U.N), a_young=int(U.age.min()))
    p = preset('A_core', rec=rec, grid_size=L, n_males=N0 // 2, n_females=N0 // 2, T=3000, max_pop=200000)
    t0 = time.time()
    ser, summ = simulate(p, seed=seed, callback=cb)
    N, B, Cc, t = ser['N'].to_numpy(), ser['births'].to_numpy(), ser['conceptions'].to_numpy(), ser['t'].to_numpy()
    o = dict(L=L, N0=N0, rec=rec, seed=seed, extinct=bool(N[-1] == 0), T_ext=int(t[-1]) if N[-1] == 0 else None,
             t_pk=int(t[np.argmax(N)]), N_pk=int(N.max()), t_last=int(t[B > 0].max()) if (B > 0).any() else 0,
             t_lastconc=int(t[Cc > 0].max()) if (Cc > 0).any() else 0, B_tot=int(B.sum()),
             sigma_psi0=st['sig0'], cert={str(e): st['cert'][e] for e in EPS}, wall=round(time.time() - t0, 1))
    with open(out, 'a') as f:
        f.write(json.dumps(o) + '\n')
