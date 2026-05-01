# Carbon trackio fork — read this first

This worktree (`Megatron-LM-trackio`, branch `carbon-trackio`) is a fork of the
Carbon `carbon-logging` branch with one small but critical change: it logs to
[trackio](https://github.com/gradio-app/trackio) (HF wandb replacement) instead
of wandb. **The main `Megatron-LM` checkout is unchanged** — Loubna's existing
training jobs continue to use it.

## What's different from `carbon-logging`

3 commits on top of `25c077eb8` (the tip of `carbon-logging` at fork time):

1. `megatron/training/config/training_config.py` — adds two CLI flags:
   - `--use-trackio` (bool, default off) — switch the wandb writer to trackio
   - `--trackio-space-id` (str, default `hf-carbon/carbon-trackio-loubna`)
2. `megatron/training/global_vars.py` — `_set_wandb_writer()` branches on
   `--use-trackio`, calls `trackio.init(project=..., name=..., space_id=...,
   resume='allow', config=<sanitized>)`, and wraps the writer with
   `_TrackioWriterShim`. The shim auto-`.item()`s torch tensors before
   `trackio.log()`. **This is the load-bearing fix** — without it, Megatron's
   `wandb_writer.log({'lm_loss': loss_tensor})` silently drops the entire run
   on `Type is not JSON serializable: Tensor`.
3. `megatron/training/wandb_utils.py` — duck-type guard so checkpoint artifact
   logging skips when the backend (trackio) doesn't expose `.Artifact`.

No other Megatron code is touched. The 19 `wandb_writer.log()` call sites in
`training.py` are unchanged — trackio matches the wandb log signature.

## How to use trackio for a Carbon run

1. Activate the megatron env (trackio is already installed):
   ```bash
   source /fsx/loubna/.megatron-cu124/bin/activate
   ```
2. In your SLURM script, source `~/.bashrc` so `HF_TOKEN` is set on the compute
   node (otherwise trackio can't push to the Space):
   ```bash
   source ~/.bashrc
   source /fsx/loubna/.megatron-cu124/bin/activate
   ```
3. Replace the wandb flags with trackio flags. Drop `--wandb-entity` and the
   `export WANDB_ENTITY=...` line:
   ```bash
   --use-trackio \
   --trackio-space-id hf-carbon/carbon-trackio-loubna \
   --wandb-project <project-name> \   # becomes the trackio project
   --wandb-exp-name ${RUN_NAME} \     # becomes the trackio run name
   --wandb-save-dir ${SAVE_PATH}/trackio \
   ```
4. **If the training entry script lives outside this worktree** (e.g.
   `pretrain_gpt_hybrid.py` and `pretrain_gpt_masked.py` in `moe-lab` hardcode
   `MEGATRON_PATH = ".../Megatron-LM"`), copy it into `examples/carbon/` here
   and `sed` the path to point to this worktree — otherwise it imports the
   unpatched arg parser from the main checkout and rejects `--use-trackio`.
   Two such copies already live in `examples/carbon/`:
   - [pretrain_gpt_masked.py](examples/carbon/pretrain_gpt_masked.py)
   - [pretrain_gpt_hybrid.py](examples/carbon/pretrain_gpt_hybrid.py)
5. Point `MEGATRON_PATH` and `TRAINING_SCRIPT` in the SLURM script at this
   worktree, e.g.:
   ```bash
   MEGATRON_PATH="/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio"
   TRAINING_SCRIPT="${MEGATRON_PATH}/examples/carbon/pretrain_gpt_hybrid.py"
   ```

## Reference launch scripts in this worktree

- [examples/carbon/run_3B_pure_dna_1T_wsd_trackio.sh](examples/carbon/run_3B_pure_dna_1T_wsd_trackio.sh)
  — 1-node short test (GBS=32, 300 iters), uses `pretrain_gpt_masked.py`.
- [examples/carbon/run_3B_hyb_from_100B_wsd_lr5e5_16n_trackio.sh](examples/carbon/run_3B_hyb_from_100B_wsd_lr5e5_16n_trackio.sh)
  — full 16-node hybrid-loss WSD continuation, uses `pretrain_gpt_hybrid.py`.

## Project / Space layout

One Space hosts many projects. Default Space: `hf-carbon/carbon-trackio-loubna`
(https://huggingface.co/spaces/hf-carbon/carbon-trackio-loubna). Pick a fresh
`--wandb-project` per experiment family (e.g. `carbon-1T-wsd-loubna`,
`carbon-hybrid-from-ce`). Every run goes under the project named in
`--wandb-project` inside that Space.

## Known issue + minimal repro

If you ever see `UserWarning: trackio could not persist failed remote metric
logs locally for run '<...>': Type is not JSON serializable: Tensor`, the
shim isn't being used (you're on the unpatched Megatron). Run the minimal
repro to confirm the bug exists upstream:
[trackio_repro.py](trackio_repro.py) + [run_trackio_repro.sh](run_trackio_repro.sh)
— launches torchrun on 1 node, logs a torch tensor, queries the Space.

---

# Upstream Megatron-LM README

<div align="center">

Megatron-LM and Megatron Core
=============================

<h4>GPU-optimized library for training transformer models at scale</h4>

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)
[![version](https://img.shields.io/badge/release-0.15.0-green)](./CHANGELOG.md)
[![license](https://img.shields.io/badge/license-Apache-blue)](./LICENSE)

<div align="left">

## About

This repository contains two components: **Megatron-LM** and **Megatron Core**.

**Megatron-LM** is a reference example that includes Megatron Core plus pre-configured training scripts. Best for research teams, learning distributed training, and quick experimentation.

**Megatron Core** is a composable library with GPU-optimized building blocks for custom training frameworks. It provides transformer building blocks, advanced parallelism strategies (TP, PP, DP, EP, CP), mixed precision support (FP16, BF16, FP8, FP4), and model architectures. Best for framework developers and ML engineers building custom training pipelines.

**[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** provides bidirectional Hugging Face ↔ Megatron checkpoint conversion with production-ready recipes.


## Quick Start

Install Megatron Core with pip:

1. Install Megatron Core with required dependencies:

    ```bash
    pip install --no-build-isolation megatron-core[mlm,dev]
    ```

2. Clone repository for examples:

    ```bash
    git clone https://github.com/NVIDIA/Megatron-LM.git
    cd Megatron-LM
    pip install --no-build-isolation .[mlm,dev]
    ```


# Latest News

- **[2026/01]** **[Dynamic Context Parallelism](https://developer.nvidia.com/blog/speeding-up-variable-length-training-with-dynamic-context-parallelism-and-nvidia-megatron-core/)** - Up to 1.48x speedup for variable-length sequence training with adaptive CP sizing.
- **[2025/12]** **Megatron Core development has moved to GitHub!** All development and CI now happens in the open. We welcome community contributions.
- **[2025/10]** **[Megatron Dev Branch](https://github.com/NVIDIA/Megatron-LM/tree/dev)** - early access branch with experimental features.
- **[2025/10]** **[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** - Bidirectional converter for interoperability between Hugging Face and Megatron checkpoints, featuring production-ready recipes for popular models.
- **[2025/08]** **[MoE Q3-Q4 2025 Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729)** - Comprehensive roadmap for MoE features including DeepSeek-V3, Qwen3, advanced parallelism strategies, FP8 optimizations, and Blackwell performance enhancements.
- **[2025/08]** **[GPT-OSS Model](https://github.com/NVIDIA/Megatron-LM/issues/1739)** - Advanced features including YaRN RoPE scaling, attention sinks, and custom activation functions are being integrated into Megatron Core.
- **[2025/06]** **[Megatron MoE Model Zoo](https://github.com/yanring/Megatron-MoE-ModelZoo)** - Best practices and optimized configurations for training DeepSeek-V3, Mixtral, and Qwen3 MoE models with performance benchmarking and checkpoint conversion tools.
- **[2025/05]** Megatron Core v0.11.0 brings new capabilities for multi-data center LLM training ([blog](https://developer.nvidia.com/blog/turbocharge-llm-training-across-long-haul-data-center-networks-with-nvidia-nemo-framework/)).

<details>
<summary>Previous News</summary>

- **[2024/07]** Megatron Core v0.7 improves scalability and training resiliency and adds support for multimodal training ([blog](https://developer.nvidia.com/blog/train-generative-ai-models-more-efficiently-with-new-nvidia-Megatron-Core-functionalities/)).
- **[2024/06]** Megatron Core added supports for Mamba-based models. Check out our paper [An Empirical Study of Mamba-based Language Models](https://arxiv.org/pdf/2406.07887) and [code example](https://github.com/NVIDIA/Megatron-LM/tree/ssm/examples/mamba).
- **[2024/01 Announcement]** NVIDIA has released the core capabilities in **Megatron-LM** into [**Megatron Core**](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core) in this repository. Megatron Core expands upon Megatron-LM's GPU-optimized techniques with more cutting-edge innovations on system-level optimizations, featuring composable and modular APIs.

</details>


# Project Structure

```
Megatron-LM/
├── megatron/
│   ├── core/                    # Megatron Core (kernels, parallelism, building blocks)
│   │   ├── models/              # Transformer models
│   │   ├── transformer/         # Transformer building blocks
│   │   ├── tensor_parallel/     # Tensor parallelism
│   │   ├── pipeline_parallel/   # Pipeline parallelism
│   │   ├── distributed/         # Distributed training (FSDP, DDP)
│   │   ├── optimizer/           # Optimizers
│   │   ├── datasets/            # Dataset loaders
│   │   ├── inference/           # Inference engines and server
│   │   └── export/              # Model export (e.g. TensorRT-LLM)
│   ├── training/                # Training scripts
│   ├── legacy/                  # Legacy components
│   ├── post_training/           # Post-training (quantization, distillation, pruning, etc.)
│   └── rl/                      # Reinforcement learning (RLHF, etc.)
├── examples/                    # Ready-to-use training examples
├── tools/                       # Utility tools
├── tests/                       # Comprehensive test suite
└── docs/                        # Documentation
```


# Performance Benchmarking

For our latest performance benchmarking results, please refer to [NVIDIA Megatron Bridge Performance Summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html).

Our codebase efficiently trains models from 2B to 462B parameters across thousands of GPUs, achieving up to **47% Model FLOP Utilization (MFU)** on H100 clusters.

![Model table](images/model_table.png)

**Benchmark Configuration:**

- **Vocabulary size**: 131,072 tokens
- **Sequence length**: 4096 tokens
- **Model scaling**: Varied hidden size, attention heads, and layers to achieve target parameter counts
- **Communication optimizations**: Fine-grained overlapping with DP (`--overlap-grad-reduce`, `--overlap-param-gather`), TP (`--tp-comm-overlap`), and PP (enabled by default)

**Key Results:**

- **6144 H100 GPUs**: Successfully benchmarked 462B parameter model training
- **Superlinear scaling**: MFU increases from 41% to 47-48% with model size
- **End-to-end measurement**: Throughputs include all operations (data loading, optimizer steps, communication, logging)
- **Production ready**: Full training pipeline with checkpointing and fault tolerance
- *Note: Performance results measured without training to convergence*

## Weak Scaling Results

Our weak scaled results show superlinear scaling (MFU increases from 41% for the smallest model considered to 47-48% for the largest models); this is because larger GEMMs have higher arithmetic intensity and are consequently more efficient to execute.

![Weak scaling](images/weak_scaling.png)

## Strong Scaling Results

We also strong scaled the standard GPT-3 model (our version has slightly more than 175 billion parameters due to larger vocabulary size) from 96 H100 GPUs to 4608 GPUs, using the same batch size of 1152 sequences throughout. Communication becomes more exposed at larger scale, leading to a reduction in MFU from 47% to 42%.

![Strong scaling](images/strong_scaling.png)


# Roadmaps

- **[MoE Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729)** - DeepSeek-V3, Qwen3, advanced parallelism, FP8 optimizations, and Blackwell enhancements


# Resources

## Getting Help

- 📖 **[Documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)** - Official documentation
- 🐛 **[Issues](https://github.com/NVIDIA/Megatron-LM/issues)** - Bug reports and feature requests

## Contributing

We ❤️ contributions! Ways to contribute:

- 🐛 **Report bugs** - Help us improve reliability
- 💡 **Suggest features** - Shape the future of Megatron Core
- 📝 **Improve docs** - Make Megatron Core more accessible
- 🔧 **Submit PRs** - Contribute code improvements

**→ [Contributing Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/contribute.html)**

## Citation

If you use Megatron in your research or project, we appreciate that you use the following citations:

```bibtex
@article{megatron-lm,
  title={Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism},
  author={Shoeybi, Mohammad and Patwary, Mostofa and Puri, Raul and LeGresley, Patrick and Casper, Jared and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:1909.08053},
  year={2019}
}
```
