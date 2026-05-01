#!/bin/bash
# Copy of run_3B_pure_dna_1T_wsd.sh shrunk for a trackio rendering test:
#   - 1 node (instead of 8)
#   - GBS=32 (instead of 256) so iters run fast
#   - 300 train iters so it finishes in ~5 min
#   - Logs to trackio (new project: carbon-1T-wsd-loubna), no wandb
#   - Uses Megatron-LM-trackio worktree for the trackio-scalarize fix
#
# Submit:
#   sbatch run_3B_pure_dna_1T_wsd_trackio.sh

#SBATCH --job-name=3B-pure-dna-1T-wsd-trackio-test
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --partition=hopper-prod
#SBATCH --output=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.out
#SBATCH --error=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.err
#SBATCH --qos=high
#SBATCH --time=1:00:00

set -x

# ---- Environment ----
source ~/.bashrc   # HF_TOKEN etc. Needed for trackio auth to the HF Space.
source /fsx/loubna/.megatron-cu124/bin/activate
module load cuda/12.4

export CUDA_DEVICE_MAX_CONNECTIONS=1
export NVTE_ALLOW_NONDETERMINISTIC_ALGO=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export NCCL_NVLS_ENABLE=0

NVIDIA_LIBS=$(python -c "import nvidia.cudnn; import os; print(os.path.dirname(nvidia.cudnn.__file__) + '/lib')")
export LD_LIBRARY_PATH=${NVIDIA_LIBS}:$LD_LIBRARY_PATH

export LD_LIBRARY_PATH=/opt/amazon/efa/lib:/opt/amazon/openmpi/lib:/opt/aws-ofi-nccl/lib:$LD_LIBRARY_PATH
export FI_EFA_USE_HUGE_PAGE=0

# ---- Paths ----
MEGATRON_PATH="/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio"
TRAINING_SCRIPT="/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio/examples/carbon/pretrain_gpt_masked.py"

MEG_DATA="/fsx/loubna/projects_v2/carbon/tokenized_data_megatron_qwen3h"
MEG_DATA_V2="/fsx/loubna/projects_v2/carbon/tokenized_data_megatron_qwen3h_v2"
SAVE_PATH="/fsx/loubna/projects_v2/carbon/checkpoints/trackio-wsd-test-${SLURM_JOB_ID}"
RUN_NAME="3B-wsd-trackio-test-$(date +%Y%m%d-%H%M%S)"

# ---- Data mix ----
DATA_PATH=""

# Fungi (10 shards)
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00203 ${MEG_DATA_V2}/gener_metadata_100k_fungi_qwen3h_v2/gener_metadata_100k_fungi_qwen3h_v2_${shard}_tokens"
done

# Invertebrate (10 shards)
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.01379 ${MEG_DATA_V2}/gener_metadata_100k_invertebrate_qwen3h_v2/gener_metadata_100k_invertebrate_qwen3h_v2_${shard}_tokens"
done

# Plant (10 shards)
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00560 ${MEG_DATA_V2}/gener_metadata_100k_plant_qwen3h_v2/gener_metadata_100k_plant_qwen3h_v2_${shard}_tokens"
done

# Protozoa (4 shards)
for i in $(seq 0 3); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.000875 ${MEG_DATA_V2}/gener_metadata_100k_protozoa_qwen3h_v2/gener_metadata_100k_protozoa_qwen3h_v2_${shard}_tokens"
done

# Vertebrate mammalian (20 shards)
for i in $(seq 0 19); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00938 ${MEG_DATA_V2}/gener_metadata_100k_vertebrate_mammalian_qwen3h_v2/gener_metadata_100k_vertebrate_mammalian_qwen3h_v2_${shard}_tokens"
done

# Vertebrate other (30 shards)
for i in $(seq 0 29); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.009823 ${MEG_DATA_V2}/gener_metadata_100k_vertebrate_other_qwen3h_v2/gener_metadata_100k_vertebrate_other_qwen3h_v2_${shard}_tokens"
done

# mRNA pure (16%, 10 shards)
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.016 ${MEG_DATA}/evo2_mrna_qwen3h/evo2_mrna_qwen3h_${shard}_tokens"
done

# mRNA splice (4%, 9 shards; shard 4 missing .idx)
for i in $(seq 0 9); do
    [ "$i" -eq 4 ] && continue
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00444 ${MEG_DATA}/evo2_mrna_splice_qwen3h/evo2_mrna_splice_qwen3h_${shard}_tokens"
done

# Prokaryote (10%, 20 shards)
for i in $(seq 0 19); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.005 ${MEG_DATA}/evo2_prokaryote_qwen3h/evo2_prokaryote_qwen3h_${shard}_tokens"
done

# ---- Parallelism (1 node, 8 GPUs) ----
TP=2
PP=1
MBS=2
GBS=32
TRAIN_ITERS=300
WSD_DECAY_ITERS=60   # ~20% decay phase, matches WSD schedule

# ---- SLURM setup ----
export HOSTNAMES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=6000
export COUNT_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

nvidia-smi
echo "Python: $(which python)"
echo "Master: $MASTER_ADDR"
echo "Nodes: $COUNT_NODE"
echo "Run name: $RUN_NAME"
echo "START TIME: $(date)"

# ---- Build training args ----
TRAINING_PARAMS=" \
    --distributed-timeout-minutes 30 \
    --tensor-model-parallel-size ${TP} \
    --pipeline-model-parallel-size ${PP} \
    --use-distributed-optimizer \
    --use-mcore-models \
    --disable-bias-linear \
    --micro-batch-size ${MBS} \
    --global-batch-size ${GBS} \
    --train-iters ${TRAIN_ITERS} \
    --manual-gc \
    --manual-gc-interval 5 \
    --transformer-impl transformer_engine \
    --no-gradient-accumulation-fusion \
    --tokenizer-type HuggingFaceTokenizer \
    --tokenizer-model hf-carbon/qwen3-hybrid-dna-tokenizer-metadata \
    --trust-remote-code \
    --data-path ${DATA_PATH} \
    --split 100,0,0 \
    --no-mmap-bin-files \
    --num-workers 2 \
    --dataloader-type cyclic \
    --num-layers 30 \
    --hidden-size 3072 \
    --ffn-hidden-size 8448 \
    --num-attention-heads 32 \
    --group-query-attention \
    --num-query-groups 4 \
    --seq-length 8192 \
    --max-position-embeddings 8192 \
    --make-vocab-size-divisible-by 1 \
    --position-embedding-type rope \
    --rotary-percent 1.0 \
    --rotary-base 500000 \
    --rotary-seq-len-interpolation-factor 1 \
    --normalization RMSNorm \
    --swiglu \
    --norm-epsilon 1e-5 \
    --attention-dropout 0.0 \
    --hidden-dropout 0.0 \
    --clip-grad 1.0 \
    --weight-decay 0.1 \
    --lr 3.0e-4 \
    --min-lr 0.0 \
    --lr-warmup-iters 30 \
    --lr-decay-iters ${TRAIN_ITERS} \
    --lr-decay-style WSD \
    --lr-wsd-decay-style linear \
    --lr-wsd-decay-iters ${WSD_DECAY_ITERS} \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --eval-iters 0 \
    --eval-interval 10000 \
    --auto-detect-ckpt-format \
    --save ${SAVE_PATH} \
    --save-interval 999999 \
    --init-method-std 0.02 \
    --log-throughput \
    --log-timers-to-tensorboard \
    --tensorboard-dir ${SAVE_PATH}/tensorboard \
    --log-interval 1 \
    --use-trackio \
    --trackio-space-id hf-carbon/carbon-trackio-loubna \
    --wandb-project carbon-1T-wsd-loubna \
    --wandb-exp-name ${RUN_NAME} \
    --wandb-save-dir ${SAVE_PATH}/trackio \
    --bf16 \
    --overlap-grad-reduce \
    --overlap-param-gather \
"

# ---- Launch ----
srun -u bash -c "
    torchrun \
        --nproc_per_node 8 \
        --nnodes ${COUNT_NODE} \
        --node_rank \$SLURM_PROCID \
        --master_addr ${MASTER_ADDR} \
        --master_port ${MASTER_PORT} \
        ${TRAINING_SCRIPT} ${TRAINING_PARAMS}
"

echo "END TIME: $(date)"
