"""Minimum reproducer: torchrun + trackio (rank 0 only logs).

Run with:
    torchrun --nproc_per_node=8 trackio_repro.py

Expected: after this script finishes, a run named 'torchrun-repro-<pid>' should
appear in https://huggingface.co/spaces/hf-carbon/carbon-trackio-loubna.
Observed bug: the run is created (trackio.init prints "Created new run") but
never actually appears in the Space dashboard, even though the background
client thread reports alive and connected.
"""

import os
import sys
import time

# Import Megatron modules (like Megatron's startup does) BEFORE trackio.init, to
# rule out whether some megatron/transformer_engine side effect (CUDA context,
# signal handlers, threading) breaks trackio.
os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")

import torch
import torch.distributed as dist

# Bring in the heavy Megatron imports chain.
sys.path.insert(0, "/fsx/loubna/projects_v2/carbon/loubna-workspace/megatron_repos/Megatron-LM-trackio")
import megatron.core  # noqa: F401 — triggers transformer_engine import


def main():
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    print(f"[rank {rank}/{world_size}] hello", flush=True)

    # Match Megatron's rank gate: only the LAST rank logs (world_size - 1).
    logger_rank = world_size - 1
    if rank == logger_rank:
        import trackio
        from trackio import context_vars
        from gradio_client import Client

        run_name = f"torchrun-repro-rank{logger_rank}-{int(time.time())}"
        print(f"[rank N-1] trackio.init name={run_name}", flush=True)
        run = trackio.init(
            project="carbon-trackio-loubna",
            name=run_name,
            space_id="hf-carbon/carbon-trackio-loubna",
            config={"kind": "torchrun-repro", "world_size": world_size},
            resume="allow",
        )

        # Give the background gradio client thread 5 s to connect.
        time.sleep(5)
        t = getattr(run, "_client_thread", None)
        print(
            f"[rank N-1] post-init: space_id={context_vars.current_space_id.get()} "
            f"client_thread_alive={bool(t and t.is_alive())} "
            f"client={getattr(run, '_client', None) is not None}",
            flush=True,
        )

        # Log 200 metrics at ~1 s interval (matches Megatron 200-iter test).
        for step in range(200):
            trackio.log({"loss": 10.0 - step * 0.01, "lr": 1e-4}, step=step)
            if step % 50 == 0:
                print(f"[rank N-1] logged step={step} "
                      f"queued_logs={len(run._queued_logs)} "
                      f"pending_uploads={len(run._queued_uploads)}",
                      flush=True)
            time.sleep(1.0)

        # Before finish: query the Space to see if our run is already visible.
        time.sleep(3)
        qc = Client("hf-carbon/carbon-trackio-loubna",
                    token=os.environ.get("HF_TOKEN"), verbose=False)
        runs = qc.predict(project="carbon-trackio-loubna",
                          api_name="/get_runs_for_project")
        print(f"[rank N-1] before finish: runs in Space = {runs}, "
              f"we expect {run_name!r} in this list", flush=True)

        # Megatron calls trackio.finish() at TWO sites in training.py (1177 and 3125).
        # Replicate that to rule out double-finish as the bug.
        print("[rank N-1] trackio.finish #1", flush=True)
        trackio.finish()
        print("[rank N-1] trackio.finish #2", flush=True)
        trackio.finish()

        time.sleep(5)
        runs_after = qc.predict(project="carbon-trackio-loubna",
                                api_name="/get_runs_for_project")
        print(f"[rank N-1] after finish: runs in Space = {runs_after}", flush=True)
        print(f"[rank N-1] EXPECTED run name: {run_name}", flush=True)

    dist.barrier()
    dist.destroy_process_group()
    print(f"[rank {rank}] done", flush=True)


if __name__ == "__main__":
    main()
