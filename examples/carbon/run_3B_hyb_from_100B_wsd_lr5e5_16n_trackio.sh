#!/bin/bash
# ============================================================================
# Trackio variant of run_3B_hyb_from_100B_wsd_lr5e5_16n.sh.
# - Uses Megatron-LM-trackio worktree (has the tensor-scalarize shim).
# - Uses local copy of pretrain_gpt_hybrid.py whose MEGATRON_PATH points to
#   the worktree (otherwise it imports the un-patched arg parser and rejects
#   --use-trackio).
# - Logs to trackio (project=carbon-1T-wsd-loubna inside Space hf-carbon/carbon-trackio-loubna).
# - All training hyperparameters identical to the wandb version:
#     PRODUCTION HYBRID SWITCH: 1T-WSD run forked at 100B tokens (iter 48000).
#     Switch loss to hybrid (BP+NL uncond), WSD schedule for the remaining 900B
#     tokens. Peak LR 5e-5, NO WARMUP, linear decay to 0 over last 20%.
#     16 nodes (TP=2, DP=64, GBS=256, MBS=2, accum=2). --finetune.
# ============================================================================

#SBATCH --job-name=3B-hyb-from-100B-wsd-lr5e5-16n-trackio
#SBATCH --nodes=16
#SBATCH --ntasks-per-node=1
#SBATCH --exclusive
#SBATCH --gres=gpu:8
#SBATCH --partition=hopper-prod
#SBATCH --output=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.out
#SBATCH --error=/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/moe-lab/slurm_logs/carbon/%x-%j.err
#SBATCH --qos=normal
#SBATCH --time=20-00:00:00

set -x

# ---- Filled-in variables ----
FORK_STEP=48000
LOSS_TYPE=hybrid
PEAK_LR=5.0e-5
RUN_SEED=3002
RUN_NAME=3B-hyb-from-100B-wsd-lr5e5-16n

# ---- Environment ----
source ~/.bashrc   # HF_TOKEN etc. Required for trackio auth to the HF Space.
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

# ---- Hybrid loss config (same as Kashif's ablation, served from worktree) ----
SCRIPT_DIR="/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio/examples/carbon"
MEGATRON_PATH="/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio"

TRAINING_SCRIPT="${SCRIPT_DIR}/pretrain_gpt_hybrid.py"
export HYBRID_BP_TOKENIZER="hf-carbon/qwen3-hybrid-dna-tokenizer-128"
export HYBRID_BP_WEIGHT=1.0
export HYBRID_NL_WEIGHT=0.15
export HYBRID_BP_LOSS_MODE=unconditional
export TOKEN_DATA_BASE="/fsx/loubna/projects_v2/carbon/tokenized_data_megatron_qwen3h"
export MASK_DATA_BASE="/fsx/kashif/carbon/tokenized_data_megatron_qwen3h"

MEG_DATA="/fsx/loubna/projects_v2/carbon/tokenized_data_megatron_qwen3h"

# Fork checkpoint: 1T WSD run @ iter 48000 (100.66B tokens).
SRC_CKPT_DIR="/fsx/loubna/projects_v2/carbon/checkpoints/megatron-3B-pure-dna-1T-generv2layout-wsd"
LOAD_PATH="/fsx/loubna/projects_v2/carbon/checkpoints/wsd1T-load-iter${FORK_STEP}"
mkdir -p "${LOAD_PATH}"
ITER_DIR=$(printf "iter_%07d" "${FORK_STEP}")
if [ ! -e "${LOAD_PATH}/${ITER_DIR}" ]; then
    ln -s "${SRC_CKPT_DIR}/${ITER_DIR}" "${LOAD_PATH}/${ITER_DIR}"
fi
echo "${FORK_STEP}" > "${LOAD_PATH}/latest_checkpointed_iteration.txt"

SAVE_PATH="/fsx/loubna/projects_v2/carbon/checkpoints/${RUN_NAME}"

# ---- Data mix (same as the 1T WSD parent run, non-v2) ----
DATA_PATH=""
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00203 ${MEG_DATA}/gener_metadata_100k_fungi_qwen3h/gener_metadata_100k_fungi_qwen3h_${shard}_tokens"
done
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.01379 ${MEG_DATA}/gener_metadata_100k_invertebrate_qwen3h/gener_metadata_100k_invertebrate_qwen3h_${shard}_tokens"
done
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00560 ${MEG_DATA}/gener_metadata_100k_plant_qwen3h/gener_metadata_100k_plant_qwen3h_${shard}_tokens"
done
for i in $(seq 0 3); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.000875 ${MEG_DATA}/gener_metadata_100k_protozoa_qwen3h/gener_metadata_100k_protozoa_qwen3h_${shard}_tokens"
done
for i in $(seq 0 19); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00938 ${MEG_DATA}/gener_metadata_100k_vertebrate_mammalian_qwen3h/gener_metadata_100k_vertebrate_mammalian_qwen3h_${shard}_tokens"
done
for i in $(seq 0 29); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.009823 ${MEG_DATA}/gener_metadata_100k_vertebrate_other_qwen3h/gener_metadata_100k_vertebrate_other_qwen3h_${shard}_tokens"
done
for i in $(seq 0 9); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.016 ${MEG_DATA}/evo2_mrna_qwen3h/evo2_mrna_qwen3h_${shard}_tokens"
done
for i in $(seq 0 9); do
    [ "$i" -eq 4 ] && continue
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.00444 ${MEG_DATA}/evo2_mrna_splice_qwen3h/evo2_mrna_splice_qwen3h_${shard}_tokens"
done
for i in $(seq 0 19); do
    shard=$(printf "%05d" "${i}")
    DATA_PATH="${DATA_PATH} 0.005 ${MEG_DATA}/evo2_prokaryote_qwen3h/evo2_prokaryote_qwen3h_${shard}_tokens"
done

# ---- Parallelism ----
TP=2
PP=1
MBS=2
GBS=256
TRAIN_ITERS=429000
WSD_DECAY_ITERS=86000

# ---- SLURM setup ----
export HOSTNAMES=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=6000
export COUNT_NODE=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | wc -l)

nvidia-smi
echo "Python: $(which python)"
echo "Master: $MASTER_ADDR"
echo "Nodes: $COUNT_NODE"
echo "Fork step: ${FORK_STEP}  (100.66B tokens from 1T WSD parent run)"
echo "Peak LR: ${PEAK_LR}  (NO warmup, start at constant phase)"
echo "Schedule: WSD constant ${TRAIN_ITERS} iters, linear decay last ${WSD_DECAY_ITERS}"
echo "Seed: ${RUN_SEED}"
echo "Run name: ${RUN_NAME}"
echo "Training script: ${TRAINING_SCRIPT}"
echo "START TIME: $(date)"

# ---- Training args ----
TRAINING_PARAMS=" \
    --distributed-timeout-minutes 60 \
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
    --tokenizer-model hf-carbon/qwen3-hybrid-dna-tokenizer-128 \
    --trust-remote-code \
    --data-path ${DATA_PATH} \
    --split 100,0,0 \
    --no-mmap-bin-files \
    --data-cache-path /fsx/loubna/projects_v2/carbon/tokenized_data_megatron_qwen3h/cache \
    --num-workers 6 \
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
    --lr ${PEAK_LR} \
    --min-lr 0.0 \
    --lr-warmup-iters 0 \
    --lr-decay-iters ${TRAIN_ITERS} \
    --lr-decay-style WSD \
    --lr-wsd-decay-style linear \
    --lr-wsd-decay-iters ${WSD_DECAY_ITERS} \
    --adam-beta1 0.9 \
    --adam-beta2 0.95 \
    --adam-eps 1e-8 \
    --seed ${RUN_SEED} \
    --eval-iters 0 \
    --eval-interval 1000 \
    --auto-detect-ckpt-format \
    --load ${LOAD_PATH} \
    --save ${SAVE_PATH} \
    --save-interval 4000 \
    --finetune \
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
