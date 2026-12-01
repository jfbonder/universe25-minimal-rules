"""EXPLORATORIO (no registrado): colonia establecida con estado social inicial al azar.
Igual que a12c_runner, pero tras construir el Universe se reemplaza s inicial por U(s_lo, 1) con el rng de la corrida.
No modifica u25/. Uso: python explor_random_s.py SPEC.json --jobs 3  (cada ensamble lleva 's_lo' además de 'set')."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12b_runner as R  # noqa
import a12c_runner as C  # noqa
from u25.model import Universe  # noqa

S_LO = {}

class RandomS(Universe):
    def __init__(self, p, rng=None):
        super().__init__(p, rng=rng)
        lo = S_LO.get("cur")
        if lo is not None:
            self.s = self.rng.uniform(lo, 1.0, size=self.s.shape[0])

R.Universe = RandomS
R.FIX = {}
R.make_params = C.make_params

if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 3
    group = R.REPO / spec["group"]; group.mkdir(parents=True, exist_ok=True)
    for ens in spec["ensembles"]:
        S_LO["cur"] = ens.get("s_lo")
        R.run_ensemble(group, ens, jobs)
    print("ALL DONE", flush=True)
