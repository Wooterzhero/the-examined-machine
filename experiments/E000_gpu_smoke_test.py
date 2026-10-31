r"""E000 - GPU smoke test.

Question: does the lab's Python see the GPU through CUDA, do bfloat16 matrix
multiplies run on it and give correct answers, and is GPU memory released
afterwards?

This script records OBSERVATIONS only. Interpretation lives in
journal/E000_gpu_smoke_test.md.

Run with:  lab run experiments\E000_gpu_smoke_test.py
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time

import torch

from milab import paths, repro, runlog


def gib(n: float) -> float:
    return round(n / 2**30, 3)


def main() -> int:
    repro.set_seed(0)
    cfg = {"matrix_size": 4096, "dtype": "bfloat16", "warmup": 3, "repeats": 20, "seed": 0}
    run = runlog.Run("E000_gpu_smoke_test", cfg)
    obs: dict = {
        "python_executable": paths.redact(sys.executable),
        "torch_version": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "hf_home": paths.redact(os.environ.get("HF_HOME", paths.HF_HOME)),
    }

    if obs["cuda_available"]:
        dev = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(dev)
        obs["gpu_name"] = props.name
        obs["compute_capability"] = f"{props.major}.{props.minor}"
        obs["vram_total_gib"] = gib(props.total_memory)
        obs["bf16_supported"] = torch.cuda.is_bf16_supported()
        free, _ = torch.cuda.mem_get_info(dev)          # whole-GPU free memory, all apps
        obs["vram_free_before_gib"] = gib(free)

        # --- timed bf16 matmul -------------------------------------------------
        n = cfg["matrix_size"]
        a = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        b = torch.randn(n, n, device=dev, dtype=torch.bfloat16)
        for _ in range(cfg["warmup"]):
            c = a @ b
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(cfg["repeats"]):
            c = a @ b
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t0) / cfg["repeats"]
        obs["bf16_matmul_ms"] = round(dt * 1000, 3)
        obs["bf16_tflops"] = round(2 * n**3 / dt / 1e12, 1)

        # --- correctness: compare a slice against float32 on the CPU --------------
        ref = a[:256].float().cpu() @ b.float().cpu()
        got = c[:256].float().cpu()
        rel_err = ((got - ref).norm() / ref.norm()).item()
        obs["bf16_vs_fp32_relative_error"] = rel_err
        obs["correctness_pass"] = rel_err < 1e-2       # bf16 carries ~3 significant digits

        # --- memory accounting -------------------------------------------------
        obs["vram_allocated_peak_gib"] = gib(torch.cuda.max_memory_allocated(dev))
        free_during, _ = torch.cuda.mem_get_info(dev)
        obs["vram_free_during_gib"] = gib(free_during)
        del a, b, c, got, ref
        torch.cuda.empty_cache()
        obs["vram_allocated_after_release_gib"] = gib(torch.cuda.memory_allocated(dev))
        free_after, _ = torch.cuda.mem_get_info(dev)
        obs["vram_free_after_release_gib"] = gib(free_after)
        # Note: the CUDA context itself (a few hundred MB) stays until this
        # process exits. `lab stop` / process exit releases it; verify with nvidia-smi.

    # --- disk ---------------------------------------------------------------------
    du = shutil.disk_usage(paths.LAB_DATA)
    obs["disk_free_gib"] = gib(du.free)
    obs["lab_data_size_gib"] = gib(sum(f.stat().st_size for f in paths.LAB_DATA.rglob("*") if f.is_file()))

    run.log(**obs)
    run.finish(obs)
    print(json.dumps(obs, indent=2))
    return 0 if obs["cuda_available"] and obs.get("correctness_pass") else 1


if __name__ == "__main__":
    sys.exit(main())
