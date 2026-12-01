"""Corridas cortas del modelo minimal (preset A_core) guardando el estado por agente cada semana.
Uso: python sim_snap.py <rec> <seed0> <n> <outdir> [L] [N0]
Semillas: NO usar 25100-25700 (reservadas)."""
import sys, os, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from u25.params import preset
from u25.model import simulate

rec = float(sys.argv[1]); seed0 = int(sys.argv[2]); n = int(sys.argv[3]); out = sys.argv[4]
L = int(sys.argv[5]) if len(sys.argv) > 5 else 30
N0 = int(sys.argv[6]) if len(sys.argv) > 6 else 400
assert not any(25100 <= s <= 25700 for s in range(seed0, seed0 + n))
os.makedirs(out, exist_ok=True)
for k in range(n):
    seed = seed0 + k
    fn = f'{out}/s{seed}.npz'
    if os.path.exists(fn):
        continue
    p = preset('A_core', rec=rec, grid_size=L, n_males=N0 // 2, n_females=N0 - N0 // 2, T=1500, max_pop=60000)
    snaps = {}
    def cb(U):
        snaps[U.t] = (U.s.astype(np.float32), U.age.astype(np.int16), U.male.copy(),
                      U.gest.astype(np.int8), U.gest_L.astype(np.int8))
    t0 = time.time()
    ser, summ = simulate(p, seed=seed, callback=cb)
    T = int(ser['t'].iloc[-1])
    ts = np.array(sorted(snaps)); idx = np.concatenate([[0], np.cumsum([len(snaps[t][0]) for t in ts])])
    cat = lambda j: np.concatenate([snaps[t][j] for t in ts]) if len(ts) else np.empty(0)
    np.savez_compressed(fn, t=ts, idx=idx, s=cat(0), age=cat(1), male=cat(2), gest=cat(3), gestL=cat(4),
                        N=ser['N'].to_numpy(), births=ser['births'].to_numpy(),
                        conceptions=ser['conceptions'].to_numpy(), tser=ser['t'].to_numpy(),
                        extinct=bool(ser['N'].iloc[-1] == 0), exploded=bool(summ.get('exploded', False)))
    print(seed, 'T', T, 'Nmax', int(ser['N'].max()), 'wall', round(time.time() - t0, 1), flush=True)
