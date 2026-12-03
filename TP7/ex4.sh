#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --qos=normal
#SBATCH --account=csc_8607
#SBATCH --gres=gpu:nvidia_h100_nvl:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=00:30:00
#SBATCH -J tp7-ex4
#SBATCH -o logs/%x-%j.out

set -euo pipefail

source tp7_env.sh

echo "===== EXERCICE 4 : CUB-200 ====="
echo "Date : $(date)"
nvidia-smi

echo "===== 1. RÉFÉRENCE IMAGENET ====="
python -u train_cub.py --tag imagenet --loss none

echo "===== 2. BATCH-HARD TRIPLET ====="
python -u train_cub.py --tag triplet --loss triplet --margin 0.2

echo "===== 3. ARCFACE ====="
python -u train_cub.py --tag arcface --loss arcface --arc-s 30 --arc-m 0.3

echo "===== EXPÉRIENCES TERMINÉES ====="
