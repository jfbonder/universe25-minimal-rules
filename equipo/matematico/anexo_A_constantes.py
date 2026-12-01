import numpy as np, math
from scipy.optimize import brentq
k=0.15; amax=120; p0=0.105; q=0.8; g0=3; amin=6; arep=80
lit=np.arange(3,11); lp=np.array([0.03,0.07,0.15,0.25,0.23,0.15,0.08,0.04]); Lbar=(lit*lp).sum()
gamma=0.15; mc=16; r=0.001; G=900
def h(a): return 1/(1+np.exp(-k*(a-amax)))
for mu in [0,0.001,0.003,0.008]:
    p=lambda a: 1-(1-h(a))*(1-mu)
    S=[1.0]
    for a in range(1,3000): S.append(S[-1]*(1-p(a)))
    S=np.array(S); LE=S[1:].sum()
    # female life-history: m(t)= expected daughters born in week t after own birth week (t>=1)
    T=400
    # state dist: alive non-pregnant prob np_, pregnant with counter c
    nonp=1.0; preg=np.zeros(g0+1); m=np.zeros(T+1)
    # at birth week 0: age 0 at reproduction (born this week) -> ages, death p(1)
    age=0
    nonp*= (1-p(1)); age=1
    for t in range(1,T+1):
        # reproduction at week t with age = age (before ageing)
        newp=np.zeros(g0+1)
        for c in range(1,g0+1):
            if c-1==0:
                m[t]+=preg[c]*Lbar*q/2; nonp+=preg[c]
            else: newp[c-1]+=preg[c]
        preg=newp
        if amin<=age<=arep:
            conc=nonp*p0; nonp-=conc; preg[g0]+=conc
        age+=1; s=1-p(age); nonp*=s; preg*=s
    R0=m.sum()
    f=lambda rho: (m[1:]*rho**(-np.arange(1,T+1))).sum()-1
    rho=brentq(f,1.0001,3)
    M=mc+math.ceil((1+r)/gamma); CM=G*(M-1)
    print(f"mu={mu} pmin={p(1):.3e} LE={LE:.2f} R0={R0:.2f} rho={rho:.4f} Td={7*math.log(2)/math.log(rho):.1f}d M={M} CM={CM} Bmax={10*CM} EB<={q*Lbar*p0*CM:.0f} EN<= {400+q*Lbar*p0*CM*LE:.3g} S6={S[6]:.4f}")
print(Lbar, (lit**2*lp).sum(), 1.001/0.15)
# leakage
for a0 in [6]:
    n=arep-a0
    print("leak one-sex", p0*r*n*(n+1)/2, "two-sex", p0*r*r*sum(u*u for u in range(1,n+1)))
print("c,c'",math.sqrt(2/k),1+1/(1-math.exp(-k)))
import numpy as np, math
from scipy.optimize import brentq
k=0.15; amax=120; p0=0.105; q=0.8; g0=3; amin=6; arep=80; Lbar=6.55
def h(a): return 1/(1+np.exp(-k*(a-amax)))
def R0(mu, amax=120, arep=80):
    p=lambda a: 1-(1-1/(1+np.exp(-k*(a-amax))))*(1-mu)
    nonp=1-p(1); preg=np.zeros(g0+1); m=0; age=1
    for t in range(1,400):
        newp=np.zeros(g0+1)
        for c in range(1,g0+1):
            if c==1: m+=preg[c]*Lbar*q/2; nonp+=preg[c]
            else: newp[c-1]+=preg[c]
        preg=newp
        if amin<=age<=arep:
            conc=nonp*p0; nonp-=conc; preg[g0]+=conc
        age+=1; s=1-p(age); nonp*=s; preg*=s
    return m
print("mu*", brentq(lambda mu: R0(mu)-1, 0.01, 0.99))
print("short life R0", R0(0.003, amax=60, arep=50))
# epsilon constants
for mu in [0,0.003]:
    pmin=1-(1-h(1))*(1-mu); lam=1-pmin; Bmax=198000; C=2*lam*Bmax/pmin
    print(mu, pmin, "C=%.3g"%C, "log10 eps=%.3g"%((C+Bmax)*math.log10(pmin)))
# sterile-phase d
d=math.ceil(math.log(2/(1-math.exp(-k)))/k); print("d",d)
# S(amax)
S=1.0
for b in range(1,121): S*=1-h(b)
print("S(amax)",S)
print("(q/2)^3",(q/2)**3,"cm",(q/2)/(1-q/2))
print("rstar",4/(q*Lbar*p0*74*75))
print("init cond fail log10", 199*math.log10(2/49)+math.log10(200*47/49+2/49))
