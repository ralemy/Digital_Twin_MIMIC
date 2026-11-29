#!/bin/bash
# =============================================================================
# Monitoring study, phase 4b preparation: unpack the HiRID 1.1.1 raw-stage parquet
# tables and survey them (mon/hirid_explore.py). Aggregate counts only, to
# $SCRATCH/mon-work/hirid/explore.json. CPU only.
#   sbatch --account=$DT_ACCOUNT [--dependency=afterok:<download job>] jobs/mon/hirid_explore.sh
#
# Unpacks into $SCRATCH/mon-work/hirid/raw (mode 700), NOT into the download
# directory, so the download tree (and its tar copy) stays exactly as fetched.
# Skips unpacking an archive whose marker file already exists (resubmission).
# =============================================================================
#SBATCH --job-name=mon-hirid-explore
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
umask 077
cd "${SLURM_SUBMIT_DIR:-$PWD}"
echo "== job ${SLURM_JOB_ID:-local} on $(hostname) at $(date) =="
SRC="${HIRID_DIR:-$SCRATCH/hirid}"
WORK="$SCRATCH/mon-work/hirid"
mkdir -p "$WORK/raw" "$WORK/ref"
chmod 700 "$WORK" "$WORK/raw"
[ -f "$WORK/ref/general_table.csv" ] || tar -xzf "$SRC/reference_data.tar.gz" -C "$WORK/ref"
for a in observation_tables_parquet pharma_records_parquet; do
  if [ ! -f "$WORK/raw/.$a.done" ]; then
    echo "unpacking $a at $(date)"
    tar -xzf "$SRC/raw_stage/$a.tar.gz" -C "$WORK/raw"
    touch "$WORK/raw/.$a.done"
  fi
done
du -sh "$WORK/raw"
module load StdEnv/2023 gcc arrow/25.0.0 python/3.11
source .venv/bin/activate
python -m mon.hirid_explore --threads "${SLURM_CPUS_PER_TASK:-4}"
echo "== finished at $(date) =="
