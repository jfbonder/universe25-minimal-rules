"""Evalúa (evaluate_run_A, sin O8b) todos los ensambles de producción results_v3/prod_A y cachea la tabla por
corrida en results/fisico_estadistico_figsA/eval/<ruta>.csv (mismo formato que figs_A.eval_ens).

  python prod_A_eval.py [--jobs 4]
"""
from __future__ import annotations
import sys, glob, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figs_A as F  # noqa: E402


def one(d):
    t = time.time()
    df = F.eval_ens(Path(d))
    return d, len(df), time.time() - t


if __name__ == "__main__":
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    dirs = sorted(str(Path(m).parent) for m in glob.glob(str(F.V3 / "prod_A/*/*/meta.json")))
    # los más grandes primero
    dirs.sort(key=lambda d: -len(list((Path(d) / "runs").glob("r*.npz"))))
    with Pool(jobs) as pool:
        for d, n, dt in pool.imap_unordered(one, dirs):
            print(f"{Path(d).relative_to(F.REPO)}: n={n} ({dt:.0f} s)", flush=True)
