# The Examined Machine

*Working title. This project is a work in progress.*

> "The unexamined life is not worth living." (Socrates)

A personal lab for learning mechanistic interpretability: looking inside a small
open-weight language model (GPT-2 small) to see how it represents concepts.
The name is the aim: examine the machine, don't take it on trust.

This is a personal learning project: I'm teaching myself the field, one experiment at a time.
As AI becomes more impactful, I want to understand how these systems work on the inside.
I'm a beginner and keep the record public.

## How this was made

The lab's code and the experiments so far (E000 to E003) were built with heavy
guidance from Claude, Anthropic's AI assistant. The commits are co-authored to
match. I could not yet redo these experiments alone from a blank page, and
working up to that is the point of this repository. The learning log marks every
session as video/reading, with Claude, or solo.

## Start here

- [`journal/LEARNING_LOG.md`](journal/LEARNING_LOG.md): the journey. Every study session, with time spent and how the work was done.
- [`journal/notes/`](journal/notes/): my notes, typed up from handwritten pages.
- [`docs/glossary.md`](docs/glossary.md): plain-language definitions of the terms I've met so far.
- [`journal/`](journal/): one write-up per experiment.
- [`notebooks/0005.ipynb`](notebooks/0005.ipynb) and [`docs/notebook_0005_guide.html`](docs/notebook_0005_guide.html): the latest notebook and an annotated diagram of every cell (download the HTML file and open it in a browser).

## Inspirations

- **[California Institute for Machine Consciousness](https://cimc.ai/) (CIMC).** An independent non-profit doing open-source research toward testable theories of consciousness, and treating the ethics as a research field of its own. The one I feel most aligned with.
- **[Reciprocal Research](https://reciprocalresearch.org/).** A nonprofit, founded and led by Cameron Berg, developing the empirical science of AI cognition and consciousness, with mechanistic interpretability as one of its tools. Berg's investigation is followed in the documentary *[Am I?](https://am-i.film/)*, directed by Milo Reed.
- **[Anthropic](https://www.anthropic.com/research).** The lab I follow most closely: its interpretability team, which publishes on the [Transformer Circuits thread](https://transformer-circuits.pub/), and its AI safety research on the [Alignment Blog](https://alignment.anthropic.com/). Several ideas in this lab come from there.

### Also following

- **Google DeepMind.** Its [research](https://deepmind.google/research/) includes a mechanistic interpretability team, which released [Gemma Scope](https://deepmind.google/discover/blog/gemma-scope-helping-the-safety-community-shed-light-on-the-inner-workings-of-language-models/), open tools for looking inside Gemma models.
- **OpenAI.** Its [research](https://openai.com/research/) includes interpretability work such as [understanding neural networks through sparse circuits](https://openai.com/index/understanding-neural-networks-through-sparse-circuits/).

### Next on my learning list

Groups I haven't looked into closely yet:

- **[Goodfire](https://www.goodfire.ai/).** An interpretability research lab building the science and tools to understand AI models.
- **[Apollo Research](https://www.apolloresearch.ai/).** Works on reducing risks from advanced AI, including evaluations of models.
- **[EleutherAI](https://www.eleuther.ai/).** A non-profit lab doing open science: models, datasets, tools and research.
- **[Transluce](https://transluce.org/).** A nonprofit lab working on public understanding and oversight of AI.

*More to come here, including why each one matters to me.*

## Goal and rules

Goal: study how the model represents emotion concepts, then move to sparse
autoencoders and causal interventions.
Rigor rules: hypotheses are written before running, observations are kept
separate from interpretations, and every run records exactly what produced it.

**Status (2026-12-13):** environment installed and verified (E000); GPT-2 small
pinned by commit hash; induction heads reproduced as a tool check (E001); first
emotion-vs-neutral probing experiment with controls (E002); one attention head
silenced with a sham control (E003). Learning the fundamentals through the Neural
Breakdown with AVB video series, guided notebooks and a browser-based study course; a steering
experiment (E005) is being planned.

**Latest (2026-12-13):** back to basics. Started a study course of Python, math and LLM
fundamentals that runs in the browser, written with Claude (not in the repo yet). Finished
the first lesson: booleans, `if`/`elif`/`else` and functions. The exercises are next.
Every session is logged in [`LOG.md`](LOG.md) and [`journal/LEARNING_LOG.md`](journal/LEARNING_LOG.md).

**Before that (2026-12-07):** notebook 0005, a "valence compass". It builds a love − hate direction
at layer 6 and scores words against it. In a test sentence, " adore" scored highest and
" despise" lowest. Across 15 words I chose, all five negative words landed below every
neutral word, but the positive words overlapped the neutral ones (group averages
+2.06 / −4.97 / −12.03). One direction, 15 words: exploration, not evidence yet.
Typed by me, guided line by line by Claude.

| Experiment | What | Result (one line) |
|---|---|---|
| [E000](journal/E000_gpu_smoke_test.md) | GPU smoke test | CUDA OK, 66.8 TFLOPS bf16, VRAM released after stop |
| [E001](journal/E001_induction_heads.md) | Reproduce induction heads in GPT-2 small | The five literature heads (L5H1, L5H5, L6H9, L7H2, L7H10) are the five strongest |
| [E002](journal/E002_emotion_probe.md) | Emotional vs neutral sentences, linear probes by layer | Separable (0.98), but ~0.88 of it is vocabulary; contextual part emerges by layers 7–9 at the last token |
| [E003](journal/E003_head_ablation.md) | Silence head L5H10 on one prompt, with a sham control | P(" John") rose 41.14% → 48.24% (+7.10 pp); the pre-run prediction said *decrease*. Notebook record and scripted reproduction agree |

## The dashboard
The dashboard runs on your own computer, not on the web: clone the repo, set up the lab, then
`lab dashboard` opens it in your browser at `127.0.0.1:8590`. It has four pages:
**Home** (lab status, model, findings), **Model Explorer** (tokens, attention, embeddings,
residual stream, logit lens, all measured live), **Experiment Explorer** (silence or scale one
attention head for one forward pass, always next to a sham control) and **Findings** (E001–E003
rebuilt from their run folders, journal text verbatim, observations and interpretations apart).
The model loads only when you press *Load model* in the sidebar. `lab dashboard stop` ends the
dashboard alone; JupyterLab keeps running. Every chart has a short *What am I looking at?* button.

Hardware/software: Windows 11, RTX 4070 SUPER (12 GB), Python 3.12, PyTorch 2.14 (CUDA 13.0),
TransformerLens 3.9, SAELens 6.54; exact versions in `uv.lock`.

## The on/off switch

Everything runs only when you start it. From any terminal in this folder:

| Command | What it does |
|---|---|
| `lab setup` | Installs Python 3.12 and all packages into `C:\Users\<you>\mi-lab-data` (first time, or to rebuild) |
| `lab start` | Launches JupyterLab (localhost only) in your browser |
| **`lab stop`** | **Terminates every lab process and frees GPU memory. Run it when you're done.** |
| `lab dashboard` | Launches the research dashboard (localhost only) in your browser; `lab dashboard stop` / `status` |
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

### GPU memory
An open Jupyter notebook keeps its GPU memory even when idle, so other programs can't use it. `lab stop` frees it.

### Full removal
Run `lab remove-data` (or delete `C:\Users\<you>\mi-lab-data`). Nothing else on
the system changed. This folder keeps the code and notes.

## Layout

```
LAB\                           synced to OneDrive, git-tracked
├── lab.cmd / lab.ps1          the on/off switch
├── pyproject.toml             declared dependencies (what we need)
├── uv.lock                    exact versions + hashes (what we got) -> reproducible installs
├── src\milab\                 shared code: paths, seeding, environment fingerprint, run logging,
│                              record readers, live-measurement and intervention helpers
├── dashboard\                 the Streamlit app (`lab dashboard`): pages, charts, explanations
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
3. `lab run experiments\download_gpt2.py -Online` fetches the model at the revision pinned in `data/models.yaml`.
4. `lab run experiments\<script>.py` with the config in `config.json`.

## Tests
`lab run -m pytest` — checks the OneDrive guard, stimulus balance and lexicon
rules, run logging, (once the model is downloaded) an offline, deterministic
GPT-2 forward pass, the record readers, the E003 reproduction against the
notebook record, the sham control, and that each dashboard page renders.

## What is and isn't in this repository
Tracked: code, docs, journal, the hand-built stimulus set (small, versioned by
SHA-256), run folders with configs/metrics/interactive figures, the executed
notebook. Not tracked (and never inside this folder): model weights, package
caches, virtual environments, activation dumps, credentials.
Run records store locations as `<LAB_ROOT>` and `<LAB_DATA>` rather than absolute
paths, so they contain no machine-specific details.

## Phases
See `docs/00_setup_proposal.md`. Phases 0–1 are done. Next come Phase 2 (a larger model,
Gemma-2-2B), Phase 3 (sparse autoencoders) and Phase 4 (causal interventions).
