"""Tabla de la serie de tamaños (salida de sim_cert_online.py) y ajuste de las medianas en ln|G|."""
import json, sys
import numpy as np
for fn in sys.argv[1:]:
    R = [json.loads(l) for l in open(fn)]
    print('==', fn)
    rows = []
    for L in sorted(set(r['L'] for r in R)):
        X = [r for r in R if r['L'] == L]
        c = [r['cert']['0.05'] for r in X]
        med = lambda v: float(np.median([x for x in v if x is not None]))
        iqr = lambda v: float(np.subtract(*np.percentile([x for x in v if x is not None], [75, 25])))
        Te = [r['T_ext'] for r in X]; tau = [x['tau'] for x in c if x]; Tc = [x['T_cert'] for x in c if x]
        miss = sum(1 for r, x in zip(X, c) if x and r['T_ext'] and r['T_ext'] > x['T_cert'])
        row = dict(L=L, n=len(X), ext=sum(r['extinct'] for r in X), Npk=med([r['N_pk'] for r in X]),
                   tpk=med([r['t_pk'] for r in X]), tlast=med([r['t_last'] for r in X]), tau=med(tau),
                   U=med([x['U'] for x in c if x]), Tcert=med(Tc), Text=med(Te), iqrT=iqr(Te),
                   gap=med([x['T_cert'] - r['T_ext'] for r, x in zip(X, c) if x and r['T_ext']]), miss=miss,
                   Uform=med([x['U_formula'] for x in c if x]))
        rows.append(row); print(row)
    lG = np.log([r['L'] ** 2 for r in rows])
    for k in ['tpk', 'tlast', 'tau', 'Text']:
        y = np.array([r[k] for r in rows])
        b1 = np.polyfit(lG, y, 1); b2 = np.polyfit(np.sqrt(lG), y, 1)
        rms = lambda b, x: float(np.sqrt(np.mean((np.polyval(b, x) - y) ** 2)))
        print(f'  {k}: pendiente en ln|G| {b1[0]:.2f} (rms {rms(b1, lG):.2f}); en sqrt(ln|G|) {b2[0]:.2f} (rms {rms(b2, np.sqrt(lG)):.2f})')
