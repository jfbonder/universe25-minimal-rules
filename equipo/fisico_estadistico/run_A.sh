#!/usr/bin/env bash
# Script único de PRODUCCIÓN del paper A (docs/analysis_plan_A.md). NO correr antes de depositar el plan.
# Uso (desde cualquier lugar):  DEPOSIT_DOI=10.5281/zenodo.XXXXXXX bash equipo/fisico_estadistico/run_A.sh
# Variables: JOBS (default 4), JOBS_HEAVY (default 2, etapas con corridas que crecen hasta max_pop), STAGES
# (default "C_confirm E1_demog E2_mobil E3_alpha E4_rec E5_size E6_found E7_morris"). Reanudable: las corridas
# ya hechas se saltean (runner a12c_runner.py; semillas SeedSequence([base_seed, rep]), en cada meta.json).
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO"
export PYTHONPATH="$REPO"
PY="${PY:-python3}"
FE=equipo/fisico_estadistico
OUT=results_v3/prod_A
JOBS="${JOBS:-4}"; JOBS_HEAVY="${JOBS_HEAVY:-2}"
STAGES="${STAGES:-C_confirm E1_demog E2_mobil E3_alpha E4_rec E5_size E6_found E7_morris}"

EVAL_SHA=0bb097c205f20ceef6fe64f006f32bf283adfb94843a8eb9c02314ebdc1e639a
U25_TREE=270cf05a98b54d120ae9fcf52f93347efdf514ea      # git rev-parse HEAD:u25 (código congelado)

# ---------------------------------------------------------------- precondiciones (abortan sin correr nada)
[ -n "${DEPOSIT_DOI:-}" ] || { echo "falta DEPOSIT_DOI: depositar docs/analysis_plan_A.md antes de producir"; exit 1; }
got=$(sha256sum u25/objectives_A.py | cut -d' ' -f1)
[ "$got" = "$EVAL_SHA" ] || { echo "SHA-256 del evaluador $got != $EVAL_SHA (registrar desvío)"; exit 1; }
git ls-files --error-unmatch "$FE/specs/prod_A/C_confirm.json" >/dev/null 2>&1 || { echo "specs/prod_A sin versionar"; exit 1; }
git diff --quiet HEAD -- u25 "$FE/specs/prod_A" || { echo "u25/ o specs/prod_A con cambios sin commit"; exit 1; }
[ "$(git rev-parse HEAD:u25)" = "$U25_TREE" ] || { echo "u25/ no es el árbol congelado $U25_TREE (registrar desvío)"; exit 1; }
$PY "$FE/make_prod_specs_A.py" >/dev/null
git diff --quiet -- "$FE/specs/prod_A" || { echo "las specs regeneradas no coinciden con las versionadas"; exit 1; }

# ---------------------------------------------------------------- meta.json de la producción (semillas y versiones)
mkdir -p "$OUT"
$PY - "$OUT/meta.json" "$EVAL_SHA" "$U25_TREE" "$DEPOSIT_DOI" <<'PYEOF'
import json, sys, glob, hashlib, subprocess, platform, time
from pathlib import Path
import numpy, scipy, pandas
fn, ev, tree, doi = sys.argv[1:5]
commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
specs = {}
for f in sorted(glob.glob("equipo/fisico_estadistico/specs/prod_A/*.json")):
    sp = json.load(open(f))
    specs[Path(f).stem] = dict(sha256=hashlib.sha256(open(f, "rb").read()).hexdigest(),
        ensembles=[dict(group=sp["group"], name=e["name"], n=e["n"], base_seed=e["base_seed"], T=e["T"], set=e["set"])
                   for e in sp.get("ensembles", [])])
meta = dict(plan="docs/analysis_plan_A.md", deposit_doi=doi, commit=commit, u25_tree=tree, evaluator_sha256=ev,
            seed_rule="numpy.random.default_rng(numpy.random.SeedSequence([base_seed, rep])), rep = 0..n-1",
            python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
            pandas=pandas.__version__, started=time.strftime("%Y-%m-%dT%H:%M:%S%z"), specs=specs)
p = Path(fn)
if p.exists():
    old = json.load(open(p))
    for k in ("commit", "u25_tree", "evaluator_sha256", "deposit_doi"):
        if old[k] != meta[k]:
            sys.exit(f"{fn}: {k} distinto de la producción en curso ({old[k]} != {meta[k]}); registrar desvío")
    meta["started"] = old["started"]
json.dump(meta, open(p, "w"), indent=1)
PYEOF

# ---------------------------------------------------------------- corridas
for st in $STAGES; do
  case "$st" in C_confirm|E5_size) j=$JOBS_HEAVY ;; *) j=$JOBS ;; esac
  echo "$(date '+%F %T') etapa $st (jobs=$j)" | tee -a "$OUT/run.log"
  $PY "$FE/a12c_runner.py" "$FE/specs/prod_A/$st.json" --jobs "$j" >> "$OUT/run.log" 2>&1
done
case " $STAGES " in *" E2_mobil "*) $PY "$FE/prod_A_mobility.py" >> "$OUT/run.log" 2>&1 ;; esac
echo "$(date '+%F %T') producción terminada. Confirmatorio: $PY $FE/prod_A_confirm.py (H1, H2); luego, UNA vez, --reserved (H3)" | tee -a "$OUT/run.log"
