# E000 — GPU smoke test

**Date:** 2026-10-30 · **Status:** done · **Run folders:** `runs/20261030_003327_E000_gpu_smoke_test` · **Commit:** initial commit (see `git log`)

## 1. Question
Does the lab's isolated Python see the RTX 4070 SUPER through CUDA, run bfloat16 matrix multiplies correctly, and release GPU memory afterwards?

## 2. Hypothesis and prediction *(written before running)*
- **H1:** The CUDA-13.0 build of PyTorch works with driver 621.01 on this GPU.
- **Predictions if H1 is true:**
  - `cuda_available = True`, `gpu_name` contains "4070 SUPER", `compute_capability = 8.9`, `bf16_supported = True`.
  - A 4096×4096 bf16 matmul achieves **40–80 TFLOPS** (GeForce Ada runs bf16 with fp32 accumulation at roughly half its headline tensor rate; 4096² won't hit peak).
  - Relative error vs. a float32 CPU reference **< 1e-2** (bf16 keeps ~3 significant digits; the error is accumulated rounding, not a bug).
  - After `del` + `empty_cache`, `vram_allocated_after_release_gib ≈ 0`; after the process exits, `nvidia-smi` returns to its pre-run baseline (~1.2 GB used by desktop apps).

## 3. What would count against it
- `cuda_available = False` (wrong wheel, driver mismatch).
- Relative error ≥ 1e-2 (broken kernels or wrong dtype path).
- GPU memory still elevated after `lab stop` (something the lab started is surviving).
- TFLOPS far below 40 (e.g. < 10) would suggest the matmul is not running on tensor cores or the GPU is throttled/shared.

## 4. Method
`experiments/E000_gpu_smoke_test.py`: 3 warm-up + 20 timed bf16 matmuls, correctness check on a 256-row slice against CPU float32, memory accounting via `torch.cuda.mem_get_info`, disk usage via `shutil.disk_usage`. Seed 0, deterministic mode on. Baseline VRAM from `nvidia-smi` before and after.

## 5. Observations
- `cuda_available = True`; `gpu_name = NVIDIA GeForce RTX 4070 SUPER`; `compute_capability = 8.9`; `bf16_supported = True`; `vram_total = 11.994 GiB`. Software: `torch 2.14.1+cu130`, CUDA build 13.0, driver 621.01, Python 3.12.13 at `mi-lab-data\venv`.
- 4096×4096 bf16 matmul: **2.058 ms → 66.8 TFLOPS** (mean of 20 after 3 warm-ups).
- Relative error vs float32 CPU reference: **2.03 × 10⁻³** (`correctness_pass = True`).
- VRAM (whole GPU, free): 10.81 GiB before → 10.52 GiB during (peak allocated by us 0.188 GiB) → 10.71 GiB after `del` + `empty_cache` (0.031 GiB still allocated in-process; the CUDA context accounts for the rest).
- After the process exited, `nvidia-smi` reported **1197 MiB used** vs **1213 MiB** measured before any lab work. 
- Disk: 184.56 GiB free after install (189.03 before → **4.56 GB** really consumed; `mi-lab-data` *appears* as 7.30 GiB because uv hard-links the package cache into the environment, so files are counted twice).
- Isolation snapshot (user/machine PATH, user env vars, `HKCU\Software\Python`, `~/.local/bin`, Run key, Startup folder, scheduled-task and service counts, `~/.jupyter` `~/.ipython` `~/.matplotlib` `~/.cache/torch` existence, global HF cache size, global uv cache size, global pip package count): **all unchanged**. LAB folder size 0.38 MB, no venv/`__pycache__` inside it.
- One `SyntaxWarning: invalid escape sequence '\E'` from a backslash in the script's docstring (fixed afterwards by making the docstring a raw string; does not affect results).

## 6. Interpretation
- **Reading:** H1 supported. Every pre-registered prediction held: CUDA works with the cu130 wheel on driver 621.01, throughput (66.8 TFLOPS) sits inside the predicted 40–80 band, the bf16 error is the size expected from 8-bit-mantissa rounding, and GPU memory returns to its pre-lab baseline once the process exits.
- **Alternative explanations:** none needed for a pass/fail check. The 16 MiB difference between the two `nvidia-smi` baselines is desktop-app noise (browsers, overlays), not a leak.
- **Confidence:** high. The test is small but every quantity was predicted in advance and all landed.
- **Practical note:** a running lab process holds ~100–300 MiB for its CUDA context even with no tensors allocated. Only process exit (`lab stop`) releases it, which is why that command exists.

## 7. Next steps
- Phase 1 (needs approval): download GPT-2 small, reproduce a known result (induction heads).
