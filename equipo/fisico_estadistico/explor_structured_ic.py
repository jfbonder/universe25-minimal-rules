"""EXPLORATORIO (no registrado): condición inicial con la estructura de Universe 25 en el día 315 (Calhoun 1973, p. 83-84):
620 ratones destetados, ~150 adultos y ~470 juveniles, en ~14 grupos sociales. Cada grupo ocupa un bloque de 3x3 celdas
centrado en una celda al azar (distintas entre grupos); adultos con edad U{8..52} semanas, juveniles U{3..8}.
Mismo modelo y parámetros que producción (A_core). No modifica u25/."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12b_runner as R  # noqa
import a12c_runner as C  # noqa
from u25.model import Universe  # noqa

CFG = {}

class Structured(Universe):
    def __init__(self, p, rng=None):
        super().__init__(p, rng=rng)
        c = CFG.get("cur")
        if not c:
            return
        rng, G, n = self.rng, p.grid_size, self.s.shape[0]
        na, ng = c["adults"], c["groups"]
        ages = np.concatenate([rng.integers(8, 53, na), rng.integers(3, 9, n - na)])
        self.age = rng.permutation(ages).astype(np.int64)
        self.birth_t = -self.age.copy()
        centers = rng.choice((G - 2) ** 2, size=ng, replace=False)
        cx, cy = 1 + centers // (G - 2), 1 + centers % (G - 2)
        g = rng.integers(ng, size=n)
        self.x = (cx[g] + rng.integers(-1, 2, n)).astype(np.int64)
        self.y = (cy[g] + rng.integers(-1, 2, n)).astype(np.int64)

R.Universe = Structured
R.FIX = {}
R.make_params = C.make_params

if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 3
    group = R.REPO / spec["group"]; group.mkdir(parents=True, exist_ok=True)
    for ens in spec["ensembles"]:
        CFG["cur"] = ens.get("structure")
        R.run_ensemble(group, ens, jobs)
    print("ALL DONE", flush=True)
