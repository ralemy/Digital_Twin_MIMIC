#!/bin/bash
# =============================================================================
# Slurm batch job: analyses of the minimal-panel article (panel_analyses.py).
# CPU only, no GPU, no Ollama. Writes aggregates only (JSON) to $PANEL_OUT.
#
#   cd "$DT_REPO"
#   bash jobs/submit.sh article_minimal_panel/panel_analyses.sh [availability|testsets|paired|all]
#   bash jobs/submit.sh --mem=4G --time=0:15:00 article_minimal_panel/panel_analyses.sh cost --logs five:<dir> ... nineteen:<dir> ...
#
# Defaults to all. "availability" repeats the experiment's step 2 over every
# eligible stay of a five-variable and a nineteen-variable config, so this job
# asks for the memory of a step-2 job (jobs/step2_extract_cohort.sh); "testsets"
# and "paired" only read the run archive and need a few GB (submit them alone
# with --mem=16G --time=0:30:00 if you like).
#
# Locations: KUO1_ARCHIVE (run archive, read only; default $SCRATCH/output),
# PANEL_OUT (default $SCRATCH/panel_analyses/out), LEAN_CONFIG and FULL_CONFIG
# (the two step-2 configs; defaults below). Account and modules come from your
# profile (~/.config/dt_profile.yml), as for the experiment's jobs.
# =============================================================================
#SBATCH --job-name=panel_analyses
#SBATCH --cpus-per-task=12
#SBATCH --mem=192000M
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out   # relative to the repo base

set -uo pipefail

source "${SLURM_SUBMIT_DIR:-$PWD}/jobs/load_profile.sh" \
    || { echo "== jobs/load_profile.sh not found — submit from the repository base: cd \$DT_REPO && bash jobs/submit.sh <job>.sh ==" >&2; exit 1; }
load_profile "$@" || exit 1
set -- "${JOB_ARGS[@]}"

cd "$DT_REPO"
WHAT="${1:-all}"
LEAN_CONFIG="${LEAN_CONFIG:-config/config_alliance_lean.yaml}"
FULL_CONFIG="${FULL_CONFIG:-config/config_alliance_full_v3_s43.yaml}"
export KUO1_ARCHIVE="${KUO1_ARCHIVE:-$SCRATCH/output}"
export PANEL_OUT="${PANEL_OUT:-$SCRATCH/panel_analyses/out}"
mkdir -p "$PANEL_OUT"

echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date): panel_analyses $WHAT =="
module load $DT_MODULES
source "$DT_REPO/.venv/bin/activate"

STAMP="$PANEL_OUT/.start_stamp"
touch "$STAMP"
python article_minimal_panel/panel_analyses.py "$WHAT" --lean-config "$LEAN_CONFIG" --full-config "$FULL_CONFIG" "${@:2}"
rc=$?
if [ $rc -eq 0 ] && [ "$WHAT" = all ]; then
    python article_minimal_panel/make_figure.py "$PANEL_OUT" || rc=$?
fi

# Pre-transfer check: nothing patient-level in the output, nothing written to the run archive.
echo "== pre-transfer check =="
grep -nE '\b[0-9]{8}\b' "$PANEL_OUT"/*.json && echo "!! 8-digit integers found: check for stay_ids before copying" \
    || echo "no 8-digit integers (no stay_ids) in $PANEL_OUT"
echo "files under $KUO1_ARCHIVE newer than the start stamp: $(find "$KUO1_ARCHIVE" -newer "$STAMP" | wc -l)"
ls -la "$PANEL_OUT"
echo "== exit code $rc at $(date) =="
exit $rc
