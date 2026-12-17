#!/bin/bash
#SBATCH -J LIG_PA2_16O_14.00
#SBATCH --account=gts-jmcdaniel43-chemx
#SBATCH -N 1
#SBATCH --gres=gpu:RTX_6000:1
#SBATCH -t 48:00:00
#SBATCH -o phoenix-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export MPLBACKEND=Agg
/storage/home/hcoda1/1/cshao48/.conda/envs/openmm_plumed/bin/python -u run_MC.py > sim.out
