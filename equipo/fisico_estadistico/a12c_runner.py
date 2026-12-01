"""Runner reanudable del paper A, etapa 12c. Igual que a12b_runner pero SIN correcciones sobre el preset (FIX = {})
y con T del preset salvo que el ensamble lo pida (sólo la ventana de la fase B usa T corto).
Uso: python a12c_runner.py SPEC.json [--jobs 4]. Semillas: SeedSequence([base_seed, rep]).
"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a12b_runner as R  # noqa: E402
from u25.params import preset  # noqa: E402

R.FIX = {}


def make_params(ens):
    kw = dict(ens.get("set", {}))
    if "T" in ens:
        kw["T"] = int(ens["T"])
    return preset(ens.get("preset", "A_core"), **kw)


R.make_params = make_params
load_ensemble = R.load_ensemble
REPO = R.REPO

if __name__ == "__main__":
    spec = json.load(open(sys.argv[1]))
    jobs = int(sys.argv[sys.argv.index("--jobs") + 1]) if "--jobs" in sys.argv else 4
    group = REPO / spec["group"]
    group.mkdir(parents=True, exist_ok=True)
    for ens in spec["ensembles"]:
        R.run_ensemble(group, ens, jobs)
    print("ALL DONE", sys.argv[1], flush=True)
