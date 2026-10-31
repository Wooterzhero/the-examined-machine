# 00 — System report and setup proposal

Status: **Phase 0 approved and installed; Phase 1 (GPT-2 small) approved and done; first emotion experiment (E002) run** — see `docs/MORNING_REPORT.md`. Phases 2 (Gemma-2-2B), 3 (SAEs) and 4 still need separate approval.
Inspected: 2026-10-30, read-only. Kept as the original plan for reference.

---

## 1. System report (observations)

| Item | Observed value | What it means for us |
|---|---|---|
| GPU | NVIDIA **RTX 4070 SUPER**, 12 GB VRAM (12,282 MiB) | Comfortable for models up to ~2–3B parameters at bf16 |
| GPU in use at idle | ~1.2 GB (desktop, browsers, Overwolf, Epic, NVIDIA overlay) | ~10.8 GB actually free for experiments |
| Compute capability | 8.9 (Ada Lovelace) | Supports bf16 natively, so half-precision runs fast without fp16 overflow issues |
| Driver | 621.01, CUDA 13.5 capable | New enough. PyTorch ships its own CUDA runtime, so **no CUDA Toolkit install needed** |
| CPU | Intel i7-14700KF, 20 cores / 28 threads | "KF" = no integrated graphics, so your display always uses some of the 4070's VRAM |
| RAM | 32 GB (~16 GB free during inspection) | Fine. Activation caches will be held in RAM or on disk, not just VRAM |
| OS | Windows 11 Home 23H2 (build 22631), 64-bit | Native Windows works for this stack; WSL not required |
| Disk | One 2 TB NVMe (WD SN580), **187 GB free (~90% full)** | Enough, but we'll budget storage and show usage in `lab status` |
| Global Python | 3.13.2, 245 packages already installed | We will **not** touch it. The lab gets its own isolated Python |
| Tools present | `uv` 0.10.8, `git` 2.52 | `uv` (environment manager) and `git` (version control) already exist, so nothing to install for these |
| Not present | conda, nvcc, Jupyter, VS Code CLI, WSL distros | None are required |
| Long paths | Enabled (`LongPathsEnabled = 1`) | Avoids a common Windows install failure |
| Script policy | Windows default (blocks `.ps1` scripts) | Lab switch will be a `lab.cmd` wrapper that bypasses policy **for its own process only** |
| Existing HF cache | 4.5 GB of speech models (Kokoro, Chatterbox, faster-whisper) | From other projects. We leave it alone and use a separate cache |
| **Workspace location** | `OneDrive\Desktop\LAB`, **synced to OneDrive** | See §2. Heavy files must not live here |

## 2. Key design decisions (recommendations, with reasons)

### 2a. Split "light" from "heavy"
OneDrive would try to upload a Python environment (~30,000 files, ~7 GB),
model weights and activation caches. That eats cloud quota, slows the PC, and
can lock files mid-install. So:

- **`LAB\` (this folder, synced):** code, notes, lab journal, small results.
  Gets OneDrive backup for free and is version-controlled with git.
- **`C:\Users\<you>\mi-lab-data\` (not synced):** Python environment, package
  cache, model weights, SAEs, large activation files. Everything in it can be
  regenerated from `LAB\`, so it's safe to delete.

### 2b. Everything off by default (your gaming/work requirement)
- **No** background services, startup entries, scheduled tasks, Docker, or WSL VMs.
- **No** system-wide changes: no PATH edits, no global environment variables,
  no registry changes, no global pip installs.
- The lab exists only while you run it. One switch controls it:

```
lab start    # opens JupyterLab in your browser (localhost only, not on the network)
lab stop     # stops every process running from the lab's Python -> frees all VRAM and RAM
lab status   # is anything running? how much VRAM is in use? how big is mi-lab-data?
lab shell    # a terminal with the lab environment active
lab run experiments\E001_example.py
```

- `lab stop` only targets processes whose executable lives inside
  `mi-lab-data`. It can't touch games or other Python programs.
- **Gaming gotcha:** an open Jupyter notebook keeps its GPU memory until the
  kernel is shut down, even if idle. Run `lab stop` before gaming.
- **Full removal:** delete `mi-lab-data\` (and `LAB\` if desired). Nothing else
  on the system will have changed.

### 2c. Isolated, pinned environment (reproducibility)
- `uv` creates the environment and writes **`uv.lock`**, a file recording the exact
  version of every package. Anyone (including future you) can rebuild the
  identical environment from it.
- **Python 3.12** for the lab, installed by `uv` into `mi-lab-data`. Interpretability
  libraries tend to lag the newest Python release; 3.12 is the conservative choice.
  Your global 3.13 stays as-is.
- Model downloads are **pinned to a specific revision hash**, so "GPT-2" always
  means the same bytes. After download, sessions run with Hugging Face offline mode on.

## 3. Proposed project layout

```
LAB\                                synced, git-tracked
├── README.md                       how to start/stop; map of the project
├── lab.cmd / lab.ps1               the on/off switch
├── pyproject.toml / uv.lock        declared + exact dependency versions
├── src\milab\                      reusable code: model loading, activation capture, run logging
├── experiments\                    E001_*.py: one script per experiment; each writes a run folder
├── notebooks\                      exploration (ideas, not evidence)
├── data\stimuli\                   hand-built text datasets (small, versioned, never edited after use)
├── runs\                           one folder per run: config, environment, metrics, interactive figures
├── journal\                        lab notebook: one entry per experiment (template below)
└── docs\                           this proposal, methods notes

C:\Users\<you>\mi-lab-data\         NOT synced, regenerable, safe to delete
├── python\  venv\  uv-cache\       interpreter, environment, package cache
├── hf\                             model weights and SAEs
└── activations\                    large tensors referenced by runs\
```

**Every run folder records automatically:** config (model + revision hash, layers,
dataset hash, seed), environment (git commit, `uv.lock` hash, torch/CUDA
versions, GPU, driver), metrics, and figures as standalone interactive HTML.

**Journal entry template:** these sections keep observation and interpretation separate.
1. Question
2. Hypothesis and prediction (*written before running*)
3. What result would count against it
4. Method (links to run folder + git commit)
5. **Observations:** what the numbers and plots show, no interpretation
6. **Interpretation:** what we think it means, alternative explanations, confidence
7. Next steps

## 4. Tools, in plain terms

| Tool | What it does for us |
|---|---|
| **PyTorch** (CUDA build) | The math engine; runs neural networks on your GPU |
| **TransformerLens** | Loads a language model with "hooks" at every internal step so we can read and modify activations. The standard teaching library for mechanistic interpretability |
| **SAELens** | Loads pretrained sparse autoencoders (SAEs), which split activations into more interpretable "features". Can also train new ones |
| **transformers / accelerate / safetensors / huggingface_hub** | Hugging Face libraries for downloading and loading model weights (TransformerLens uses them underneath) |
| **datasets** | Loads text corpora (for activation statistics and SAE work) |
| **numpy / pandas / scikit-learn** | Arrays, tables, and simple ML: PCA and linear probes |
| **plotly / circuitsvis** | Interactive charts and attention-pattern viewers that save as standalone HTML |
| **JupyterLab / ipywidgets** | Notebook interface for exploration (runs only after `lab start`) |
| **pyyaml / tqdm** | Config files, progress bars |

Deferred, separate approval if ever needed: `nnsight` (alternative intervention
library), `umap-learn`, quantization libraries. (Quantizing a model changes the
activations we're studying, so it's a last resort.)

## 5. Installation plan, by phase (each phase needs your approval)

### Phase 0: Foundation (no models)
1. Create `C:\Users\<you>\mi-lab-data\`.
2. `uv` installs Python 3.12 there (~30–40 MB download).
3. Create the environment and install the packages in §4 (~3–5 GB download,
   ~6–8 GB on disk, most of it PyTorch + CUDA libraries).
4. Write `lab.cmd`/`lab.ps1`, README, journal template, run-logging helper; `git init`.
5. **Verification:** GPU smoke test (PyTorch sees the 4070 SUPER, bf16 matmul runs,
   VRAM is fully released after `lab stop`). Logged as journal entry E000.

### Phase 1: First look inside a model
- Download **GPT-2 small** (124M parameters, ~0.55 GB). Ungated, the most-studied model in interpretability.
- Interactive attention-pattern and logit-lens visualizations.
- **Calibration:** reproduce a known result (induction heads) before trusting our
  tools on new questions.

### Phase 2: Emotion representations
- Build a controlled stimulus set: emotion conveyed **with and without** explicit
  emotion words, matched templates, length/sentiment controls. Otherwise we may
  find "the word *sad*" rather than "the concept of sadness".
- Extract residual-stream activations, PCA views, linear probes on held-out data,
  with controls (shuffled labels, random directions).
- Scale to **Gemma-2-2B** (~10 GB download; ~5 GB VRAM at bf16). It is **gated**:
  you'd accept Google's license on huggingface.co and log in yourself.

### Phase 3: Sparse autoencoders
- Pretrained SAEs: GPT-2 small SAEs, then **Gemma Scope** for Gemma-2-2B (~0.3 GB
  per layer; we'd fetch a few layers). Check at that point whether newer SAE
  releases fit better.
- Find features responsive to emotion stimuli; optionally train a small SAE to learn how they work.

### Phase 4: Causal interventions
- Activation patching, ablation, and steering with emotion directions / SAE
  features. Probes only show information is *present*; interventions test whether
  the model *uses* it.

**Storage budget:** ~30–60 GB over the project's life (activation caches are the
wildcard; we'll cache selectively). `lab status` reports usage.
**VRAM budget:** ~10.8 GB usable. Larger models (e.g. 9B) won't fit unquantized
and are out of scope for now.

## 6. Rigor practices we'll follow
- Pre-register hypothesis and prediction in the journal **before** running.
- Reproduce known results before claiming new ones.
- Baselines and controls for every claim; held-out test data; multiple seeds;
  effect sizes with confidence intervals.
- Treat max-activating examples, probe accuracy and pretty plots as *suggestive*;
  causal tests are the stronger evidence.
- Runs and raw data are append-only; nothing is edited after the fact
  (one documented exception: `docs/03_history_rewrite.md`).

## 7. Decisions for you
1. Approve **Phase 0**? (No model downloads in Phase 0.)
2. Accept the defaults above (heavy data in `C:\Users\<you>\mi-lab-data`,
   Python 3.12 via `uv`)? Or tell me what to change.
