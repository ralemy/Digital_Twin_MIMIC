#!/bin/bash
#SBATCH --job-name=kuo1_r1
#SBATCH --account=def-CHANGEME
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=124G
#SBATCH --time=4:00:00
#SBATCH --output=%x-%j.out
# R1 (Article 1, Kuo review): full_pipeline_no_critic in L3 (ror_lean_exp5), Med42-70B.
# Usage: sbatch [--time=1:00:00] r1_job.sh dryrun|full
set -euo pipefail
MODE=${1:?dryrun or full}
R=${KUO1_R1_DIR:-$SCRATCH/kuo1_r1}
export DT_REPO=${DT_REPO:-$HOME/Digital_Twin_MIMIC}
CONFIG=$DT_REPO/article_orchestration/r1/config_alliance_lean_exp5_tuned_r1.yaml
export DT_RESULTS_DIR=$R/dt_results
export DT_LOG_DIR=$R/logs
export DT_WANDB_DISABLED=1 WANDB_MODE=disabled
export OLLAMA_MODELS=$SCRATCH/ollama-local/models
export PATH=$HOME/ollama-local/bin:$PATH
touch $R/.start_stamp_$SLURM_JOB_ID
echo "== job $SLURM_JOB_ID ($MODE) on $(hostname) at $(date); exp1 commit $(git -C $DT_REPO rev-parse --short HEAD) =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd $DT_REPO
module load StdEnv/2023 python/3.11          # as L3's runs (profile default)
source $DT_REPO/.venv/bin/activate
source jobs/ollama_lib.sh
start_ollama "$CONFIG"                        # fails unless Ollama finds the GPU through CUDA
require_models "$CONFIG" all
ollama --version
T0=$(date +%s)
if [ "$MODE" = dryrun ]; then
    R1_CONFIG=$CONFIG python article_orchestration/r1/r1_dryrun.py
else
    python src/calibrate.py --config-file "$CONFIG" --conditions full_pipeline_no_critic
    T1=$(date +%s); echo "== calibrate wall time: $((T1 - T0)) s =="
    python src/run_experiment.py --config-file "$CONFIG" --conditions full_pipeline_no_critic
    echo "== run_experiment wall time: $(( $(date +%s) - T1 )) s =="
fi
echo "== $MODE wall time: $(( $(date +%s) - T0 )) s =="
echo "== files under $SCRATCH/output newer than the job start: $(find $SCRATCH/output -newer $R/.start_stamp_$SLURM_JOB_ID | wc -l) =="
[ ! -f $R/inputs_sha256_before.txt ] || sha256sum -c $R/inputs_sha256_before.txt
echo "== job $SLURM_JOB_ID finished at $(date) =="
