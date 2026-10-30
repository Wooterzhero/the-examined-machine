# MI Lab — personal mechanistic interpretability laboratory

Goal: look inside a small open-weight language model, study how it represents
emotion concepts, then move to sparse autoencoders and causal interventions.
Rigor rules: hypotheses are written before running, observations are kept
separate from interpretations, and every run records exactly what produced it.

## The on/off switch

Everything runs only when you start it. From any terminal in this folder:

| Command | What it does |
|---|---|
| `lab setup` | Installs Python 3.12 and all packages into `C:\Users\<you>\mi-lab-data` (first time, or to rebuild) |
| `lab start` | Launches JupyterLab (localhost only) in your browser |
| **`lab stop`** | **Terminates every lab process and frees GPU memory. Run this before gaming.** |
| `lab status` | Shows what's running, GPU memory, disk space, data-folder size |
| `lab run experiments\E000_gpu_smoke_test.py` | Runs a script with the lab's Python |
| `lab shell` | Opens a terminal with the lab environment active |
| `lab remove-data` | Deletes the data folder entirely (asks for confirmation) |

Add `-Online` to `start`, `run` or `shell` to allow Hugging Face downloads; by
default they are blocked, so nothing is fetched by accident.

### What the lab never does
- No Windows services, startup entries or scheduled tasks.
- No changes to PATH, the registry, system settings or your global Python.
- No files bigger than a few MB in this synced folder. Heavy files go to `mi-lab-data`.
- `lab stop` only touches processes whose `.exe` lives inside `mi-lab-data`.

### Gaming / work gotcha
An open Jupyter notebook keeps its GPU memory even when idle. `lab stop` first.

### Full removal
Run `lab remove-data` (or delete `C:\Users\<you>\mi-lab-data`). Nothing else on
the system changed. This folder keeps the code and notes.

## Layout

```
LAB\                           synced to OneDrive, git-tracked
├── lab.cmd / lab.ps1          the on/off switch
├── pyproject.toml             declared dependencies (what we need)
├── uv.lock                    exact versions + hashes (what we got) -> reproducible installs
├── src\milab\                 shared code: paths, seeding, environment fingerprint, run logging
├── experiments\               E###_*.py, one script per experiment
├── notebooks\                 exploration (ideas, not evidence)
├── data\stimuli\              hand-built text datasets (small, versioned, never edited after use)
├── runs\                      one folder per run: config, environment, metrics, HTML figures
├── journal\                   lab notebook: one entry per experiment (see TEMPLATE.md)
└── docs\                      proposal, methods notes

C:\Users\<you>\mi-lab-data\    NOT synced; everything here is regenerable
├── python\  venv\  uv-cache\  interpreter, environment, package cache
├── hf\                        model weights and SAEs (Hugging Face cache)
├── activations\               large tensors referenced by runs\
└── jupyter\ ipython\ ...      tool config that would otherwise land in your user profile
```

## Reproducing a result
1. `git checkout <commit>` recorded in the run's `environment.json`.
2. `lab setup` rebuilds the identical environment from `uv.lock`.
3. `lab run experiments\<script>.py` with the config in `config.json`.

## Phases
See `docs/00_setup_proposal.md`. Phase 0 (environment) is installed; Phase 1
(first model download) needs separate approval.
