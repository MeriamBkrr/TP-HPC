#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_l4:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:15:00
#SBATCH -J tp8-ex7
#SBATCH -o logs/%x-%j.out

set -euo pipefail

source tp8_env.sh

# Bonus : EASE, choix de lambda sur la validation
python -u baselines.py --model ease --split llo --tag ease
