import json, sys
import numpy as np
R = json.load(open(sys.argv[1]))
def q(x): x = np.asarray([v for v in x if v is not None], float); return np.percentile(x, [0, 5, 25, 50, 75, 95, 100]).round(1) if x.size else None
print('n', len(R), 'extintas', sum(r['extinct'] for r in R))
for k in ['T_ext', 't_pk', 't_last', 't_lastconc', 'sigma_psi0', 'B_tot']:
    print(f'{k:12s}', q([r[k] for r in R]))
for e in ['0.05', '0.01']:
    C = [r['cert'][e] for r in R]
    ok = [c for c in C if c is not None]
    print(f'eps={e}: certificadas {len(ok)}/{len(R)}')
    if not ok: continue
    for k in ['tau', 'U', 'T_cert', 'U_formula', 'N_tau']:
        print(f'  {k:10s}', q([c[k] for c in ok]))
    gap = [r['cert'][e]['T_cert'] - r['T_ext'] for r in R if r['cert'][e] and r['T_ext']]
    print('  T_cert-T_ext', q(gap), 'viol (T_ext>T_cert):', sum(g < 0 for g in gap))
    print('  tau - t_last', q([r['cert'][e]['tau'] - r['t_last'] for r in R if r['cert'][e]]))
    print('  concepción después de tau:', sum(c['lastconc_after_tau'] for c in ok))
    Tc = np.array([c['T_cert'] for c in ok]); Te = np.array([r['T_ext'] for r in R if r['cert'][e]])
    for qq in [0.5, 0.9, 0.95]:
        print(f'  cuantil {qq}: T_cert {np.quantile(Tc, qq):.0f}  T_ext {np.quantile(Te, qq):.0f}')
