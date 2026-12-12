#!/bin/bash -l
# Fine-tune joint stage 1 on the start of defending spells, one A40 GPU (NHR@FAU Alex).
#   sbatch jobs/finetune_stage1.sbatch --from runs/stage1/<joint run> [extra finetune_stage1 args]
# Submit from the project root; logs go to runs/slurm/ (create it first).
#SBATCH --job-name=tt_ft_stage1
#SBATCH --partition=a40
#SBATCH --gres=gpu:a40:1
#SBATCH --time=03:00:00
#SBATCH --output=runs/slurm/%x_%j.out
#SBATCH --export=NONE

unset SLURM_EXPORT_ENV
cd "$SLURM_SUBMIT_DIR"
export PYTHONPATH="$SLURM_SUBMIT_DIR"
export XDG_CACHE_HOME="$WORK/.cache" MPLCONFIGDIR="$WORK/.cache/matplotlib" PIP_CACHE_DIR="$WORK/.cache/pip"
export OMP_NUM_THREADS=8
PY="${TT_PYTHON:-$WORK/software/private/conda/envs/tactical_toggle/bin/python}"

nvidia-smi --query-gpu=name,memory.total --format=csv
"$PY" -m tactical_toggle.finetune_stage1 --device cuda --name "finetune_${SLURM_JOB_ID}" "$@"
