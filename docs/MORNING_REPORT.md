# Morning report — overnight build of 2026-10-30

**TL;DR.** Phase 0 and Phase 1 are done and verified; the lab turns on and off cleanly and frees the GPU; GPT-2 small is pinned; a known result (induction heads) was reproduced exactly; the first emotion experiment ran with full controls and produced a clear, *honestly negative-leaning* finding about our stimuli. Everything is committed locally. The one blocked item is GitHub: the `gh` CLI is not installed, so creating the private repository and pushing is left for you (two commands, §6). The lab is **OFF**.

---

## 1. What works (each item was tested, not assumed)

| Area | Evidence |
|---|---|
| **Isolated environment** | Python 3.12.13 + 190 packages in `C:\Users\<you>\mi-lab-data\venv`; `torch 2.14.1+cu130`, `transformer-lens 3.9.0`, `sae-lens 6.54.12`, `transformers 5.22.0`, `plotly 7.1.0`, `jupyterlab 4.6.5`. Every version is pinned with hashes in `uv.lock`. |
| **No system changes** | Snapshot before/after of user & machine PATH, user env vars, `HKCU\Software\Python`, `~/.local/bin`, Run key, Startup folder, scheduled-task and service counts, Jupyter/IPython/matplotlib/torch profile dirs, global HF cache size, global uv cache size, global pip package count: **all unchanged by the lab.** (One change was observed and is *not* ours: the Antigravity IDE appended `…\Antigravity IDE\bin` to your user PATH and dropped `Antigravity.lnk` into the LAB folder at 00:46; I left the file alone, excluded `*.lnk` from git.) |
| **OneDrive hygiene** | LAB folder is 4.2 MB; no venv, no `__pycache__` (bytecode is redirected to the data folder), no file over 1.7 MB. |
| **GPU** (E000) | CUDA available on the RTX 4070 SUPER (cc 8.9); bf16 matmul 66.8 TFLOPS; bf16-vs-fp32 error 2×10⁻³; VRAM returns to desktop baseline after the process exits. |
| **`lab start / status / stop`** | Tested twice with a *bystander* (your global Python 3.13 sleeping, same exe name). JupyterLab bound to **127.0.0.1 only** (checked with `Get-NetTCPConnection`); `status` listed all 5 lab processes; `stop` shut Jupyter down gracefully, force-stopped a worker holding ~1 GiB VRAM, closed port 8888; GPU memory fell from 2392 to 1171 MiB (below the pre-test baseline); **the bystander survived**. |
| **`lab run`** | Forwards arbitrary Python arguments (`-m pytest`, `-c …`); `-Online` flips the Hugging Face download gate (default: blocked). |
| **Tests** | `lab run -m pytest`: **10 passed** (OneDrive guard, stimulus balance, lexicon rules, run logging, offline + deterministic GPT-2 load). |
| **GPT-2 small** | Downloaded weights + tokenizer only (525 MiB) into the data folder; pinned at commit `607a30d783dfa663caf39e06633721c8d4cfcd7e` in `data/models.yaml`; loads fully offline. |
| **E001 induction heads** | The five heads cited in the literature (L5H1, L5H5, L6H9, L7H2, L7H10) are exactly the five strongest in our measurement (0.84–0.94); previous-token head L4H11 = 0.99; loss 12.4 → 0.43 nats on the repeated copy. Tooling validated. |
| **E002 emotion probe** | 1000 sentences, 13 residual-stream points, grouped cross-validation, shuffled-label and length-only controls, transfer tests, 4-way category probes; 5 interactive figures. Results in §3. |
| **Notebook** | `notebooks/01_first_look_gpt2.ipynb` generated from code and executed without errors (tokens, next-token distribution, CircuitsVis attention, logit lens). |
| **Run index** | `runs/index.html` links every run's figures. |
| **Git** | Local repository on branch `main`; commit `3a57579` (scaffolding + E000/E001) and a second commit with E002, docs and the lab-switch fixes. |

## 2. What failed, and what I did about it (≤ 3 attempts each)

| # | Problem | Fix | Attempts |
|---|---|---|---|
| 1 | GPT-2 download 404'd: the `gpt2` alias repo stores weights on Hugging Face's Xet backend and the Xet token endpoint doesn't follow the alias redirect. | `HF_HUB_DISABLE_XET=1` in the lab environment (classic HTTP download; Xet is only a transfer optimisation). | 1 |
| 2 | Offline load failed: pinning by commit hash leaves no `refs/main`, and TransformerLens re-loads the tokenizer by name (`"gpt2"`, branch `main`). | Load weights/tokenizer from the pinned snapshot *directory* and pass `revision=<hash>` to TransformerLens' internal config call. | 2 (passing `revision` alone was not enough) |
| 3 | `lab run -m pytest -p …`: PowerShell prefix-matched `-p` onto the script's own `-Port` parameter. | Removed the `param()` block; arguments are parsed by hand. A second bug (a one-element array unrolled to a string) was fixed by `@(… | Select-Object -Skip 1)`. | 2 |
| 4 | `lab start` kept *scripted* callers open: the server inherited the console's handles via PowerShell's stdout redirection. | Launch through a hidden `cmd.exe` (ShellExecute, no inherited handles); track the server by Jupyter's own runtime file instead of a PID file. | 1 |
| 5 | `SyntaxWarning` from backslashes in docstrings; a quoting bug in my own test script. | Raw docstrings; quoted arguments. | 1 each |

Nothing is left in a broken state. A stray run folder (`runs/20261030_003601_E001…`) from the failed load in #2 is kept as a record (no results in it).

## 3. What I learned (research)

**E001** gave us confidence in the pipeline: with no tuning, the heads the literature names fell out as the top five.

**E002 — the useful surprise.** The pre-registered question was whether GPT-2's activations separate emotional from neutral sentences *beyond* the presence of emotion words. The headline numbers look great (implicit-emotion vs neutral: balanced accuracy 0.98 at layer 7; explicit: 1.00; 4-way emotion category within the implicit set: 0.76 at layer 9 vs 0.25 chance; shuffled-label control 0.48–0.57; length-only baseline 0.57). But the same implicit-vs-neutral probe already scores **0.88 on the embedding layer**, i.e. on a bag of token embeddings with no context at all. So most of the separation is *vocabulary*: the implicit-emotion sentences use verbs like *slammed, sobbed, trembled, grinning* and the neutral sentences are household chores. The stimulus set does not isolate "emotion" from "the vocabulary of emotional behaviour", and no probe can tell those apart after the fact.

What *does* carry information about the model's computation is the layer-wise change: mean-pooled accuracy rises 0.88 → 0.98 with depth, and at the **last token** (always a period) nothing is decodable at layer 0 but almost everything is by layers 7–9. That is a real observation about information being *moved* to the final position by attention over the first ~7 layers. The transfer tests (train on explicit, test on implicit: 0.75–0.85) are consistent with a shared direction, but equally consistent with "anything vs. chores".

Lesson for the method: every probe result must be reported as a **delta over the layer-0 (bag-of-embeddings) probe**, and the neutral class must be arousal- and lexically matched. That is the first task for `emotion_v2`. Full observations/interpretation with alternatives and confidence levels: `journal/E002_emotion_probe.md`.

Smaller lessons: TransformerLens 3.9 marks `HookedTransformer` as deprecated in favour of `TransformerBridge` (it still works; our versions are pinned, so this is a future migration, not a risk). On Windows without Developer Mode the Hugging Face cache copies files instead of symlinking; harmless, slightly more disk.

## 4. Resource usage against the limits

- **Disk:** the data folder *reports* 7.8 GB (venv 3.56 + uv cache 3.63 + GPT-2 0.51 + activations 0.07 + Python 0.06) but uv hard-links the cache into the environment, so real consumption is ≈ 5 GB. Budget was 20 GB. Free space: ~186 GB.
- **Downloads:** Python 3.12 (~30 MB), packages (~3.6 GB, mostly PyTorch + CUDA libraries), GPT-2 small (525 MiB). **No other model or dataset.**
- **GPU after shutdown:** ~1.2 GB used, all by your desktop apps (browsers, overlays). See §9.
- **Network:** PyPI, the PyTorch wheel index and huggingface.co only. Nothing uploaded.

## 5. Guardrail checklist

1. Only LAB and `mi-lab-data` modified — **yes.** (For transparency: I also wrote my own session notes under `~\.claude\projects\…\memory`, the assistant's memory folder, not lab files.)
2. No Windows settings / drivers / registry / startup / unrelated programs — **yes** (PATH change observed was made by the Antigravity IDE, not the lab).
3. No admin, no bypassing protections — **yes.** `lab.cmd` uses `-ExecutionPolicy Bypass` *for its own process only*; the system policy is unchanged.
4. No personal files, credentials, browser sessions, unrelated OneDrive content — **yes.** Note: `lab start` opens your default browser at `http://127.0.0.1:8888`; the two start tests therefore opened two localhost tabs (now dead) in your browser.
5. ≤ 20 GB — **yes** (≈ 5 GB).
6. No models beyond GPT-2 small — **yes.**
7. No paid/cloud services, uploads, account changes — **yes.**
8. Localhost only, nothing at startup — **yes** (verified bind address; no Run/Startup/task entries).
9. No disabling of safety checks or self-granted permissions — **yes** (the HF download gate stays closed by default; `-Online` is explicit per command).
10. Stop and document when authorization is needed — **yes:** GitHub (below).

## 6. Needs your action or approval

**A. GitHub (repository created, nothing pushed yet).** Target: `https://github.com/Wooterzhero/interpretability-lab`, set as the local `origin` remote. Status on 2026-10-30: the push is on hold for two reasons.

1. GitHub reports the repository as **public** (`"private": false`, readable without logging in). It is empty, so nothing is exposed. It must be switched to private in the repository's Settings before pushing; `gh` is not installed and the lab does not change GitHub settings.
2. The two original commits still contain the Windows username inside absolute paths. Current files are clean, so a normal push would keep the history but include those old versions. Removing them would rewrite both commits and change the hashes recorded in the run folders. This is your decision.

Windows usernames and absolute paths have been removed from all tracked files: run records and `data/models.yaml` now use `<LAB_ROOT>` / `<LAB_DATA>`, and new runs write those placeholders automatically (`paths.redact`). `C:\Users\<you>\...` in the docs is a generic placeholder. This redaction is the only edit made to past run records.

**B. Research next step (recommended, no downloads needed):** build `emotion_v2` stimuli with high-arousal *non-emotional* neutral sentences, length-matched, several syntactic frames; re-run E002 reporting deltas over the layer-0 probe; then a per-token analysis of the probe direction. I can do this on request.

**C. Still needs explicit approval before any download:** Gemma-2-2B (Phase 2, gated license), sparse-autoencoder weights (Phase 3), any new tool.

**D. Optional system setting (your call, not required):** enabling Windows *Developer Mode* lets the Hugging Face cache use symlinks (saves disk on future downloads). I did not change it.

**E. Website:** planning notes only, as requested — `docs/02_website_plan.md` (features ranked, three architecture options with a recommendation, publish-by-run-id workflow, decisions for tomorrow). Nothing built.

## 7. Where things are

```
LAB\
  README.md                      how to run / stop / reproduce; experiment table
  lab.cmd, lab.ps1               the switch (setup/start/stop/status/run/shell/env/remove-data)
  pyproject.toml, uv.lock        dependencies and exact pins
  src\milab\                     paths, repro, sysinfo, runlog, models (pinned GPT-2), stimuli
  experiments\                   E000, E001, E002, download_gpt2, build_stimuli, build_index
  notebooks\01_first_look_gpt2.ipynb (+ build_notebooks.py that generates and executes it)
  data\stimuli\emotion_v1.jsonl  1000 sentences + .sha256   data\models.yaml  model pin
  runs\                          one folder per run; runs\index.html lists them
  journal\                       E000–E002 entries (pre-registered predictions, observations, interpretation)
  docs\                          00 proposal · 01 reading results · 02 website plan · this report
  tests\test_milab.py
C:\Users\<you>\mi-lab-data\      venv, uv cache, Python, HF cache (GPT-2), activations, logs — deletable
```

## 8. Known warts / small things to be aware of
- Interactive figures load Plotly from a CDN when opened (small files; needs internet to *view*; nothing is sent).
- `HookedTransformer` deprecation warning on every model load (cosmetic; pinned versions).
- The E002 length-only baseline (0.57) shows a *small* length confound: implicit sentences average ~0.5 token longer than neutral. v2 will match lengths.
- `lab stop` closes JupyterLab without asking; unsaved notebook edits would be lost (JupyterLab autosaves every 2 min by default).

## 9. Shutdown verification (appended automatically at the end of the session)
Run at 2026-10-30 00:57 after the final commit was staged.

```text
[lab] Nothing from the lab is running (lab is OFF).
[lab] GPU memory in use (whole system): 1127 / 12282 MiB

[lab] LAB  = C:\Users\<you>\OneDrive\Desktop\LAB
[lab] DATA = C:\Users\<you>\mi-lab-data  (installed: True)
[lab] Lab processes running: none  -> lab is OFF
[lab] GPU memory in use (whole system): 1120 / 12282 MiB
[lab] Disk C: free: 185.3 GB
[lab] DATA size: 7.82 GB
[lab] LAB hygiene: OK (no files > 50 MB, no venv/__pycache__; LAB size 0 GB)
```

Lab processes with an executable inside mi-lab-data: 0. Port 8888 listening: False. Pre-lab GPU baseline this evening: 1213 MiB.

