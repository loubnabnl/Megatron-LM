#!/bin/bash
#SBATCH --job-name=trackio-repro
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --partition=hopper-prod
#SBATCH --output=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.out
#SBATCH --error=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.err
#SBATCH --qos=high
#SBATCH --time=0:30:00

set -x

source ~/.bashrc
source /fsx/loubna/.megatron-cu124/bin/activate

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=6005

srun -u bash -c "
    torchrun \
        --nproc_per_node 8 \
        --nnodes 1 \
        --node_rank \$SLURM_PROCID \
        --master_addr ${MASTER_ADDR} \
        --master_port ${MASTER_PORT} \
        /fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio/trackio_repro.py
"
