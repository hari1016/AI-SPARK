#!/bin/bash
#SBATCH --mem=32g
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=ghx4
#SBATCH --time=15:00:00
#SBATCH --job-name=demo
#SBATCH --account=bewi-dtai-gh
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
#SBATCH -o %J.out

set -oe pipefail

module load python
module load cuda/12.4
module load python/miniforge3_pytorch/2.5.0

source aispark/bin/activate

python3 LLM_demo_reasoning.py