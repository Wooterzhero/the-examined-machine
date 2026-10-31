# 01 — How to read what the lab produces

## Where results live
- **`runs/<timestamp>_<name>/`** — one folder per execution of an experiment script. Never edited after the fact, with one documented exception (`docs/03_history_rewrite.md`).
  - `config.json` — the parameters used (model revision, stimulus file + hash, seeds, probe settings).
  - `environment.json` — what produced it: Python/torch/CUDA versions, GPU, driver, git commit (+ whether the tree was dirty), `uv.lock` hash, key package versions, Hugging Face offline flag.
  - `metrics.json` / `summary.json` — the numbers.
  - `*.html` — interactive figures. Open in any browser; hover for values, use dropdowns to switch layers. They load Plotly from a CDN, so they need internet to *view* (keeps files small; nothing is uploaded).
  - `runs/index.html` — a generated list of every run with links (`lab run experiments\build_index.py` to refresh).
- **`journal/E###_*.md`** — the lab notebook. Sections 1–4 are written *before* the run (question, hypothesis, what would count against it, method); sections 5–7 after (observations, interpretation, next steps).
- **`notebooks/`** — exploration. Fine for building intuition; not evidence.

## Observation vs interpretation
An *observation* is what the file says: "probe balanced accuracy at layer 6 = 0.83 ± 0.04".
An *interpretation* is what we think it means: "layer 6 carries an emotion-related direction".
Every interpretation should name at least one alternative explanation and a confidence level. If you catch yourself writing "the model understands…", stop and write what was measured.

## Reading the main figure types
| Figure | What it shows | Common misreadings |
|---|---|---|
| Layer × head heatmap (E001) | One score per attention head, e.g. how much it attends to "the token after the previous occurrence" | A high score says the head *does* this on *this* input; it does not say that is the head's only job |
| Loss-by-position (E001) | Next-token loss at each position; a drop after the repeat means in-context copying | Absolute loss values depend on how the random tokens were sampled |
| PCA scatter (E002) | Each point is a sentence; axes are the two directions of largest variance in that layer's activations | PCA is unsupervised: clusters that *don't* separate by colour say nothing about linear decodability, and clusters that do may reflect length, syntax or punctuation |
| Probe accuracy by layer (E002) | How well a linear classifier trained on activations predicts the label, on sentences whose *predicate* it never saw | Above-chance decoding means the information is *present*, not that the model *uses* it (that needs an intervention, Phase 4). Always compare against the shuffled-label and length-only lines |

## Reproducing a run
```
git checkout <commit from environment.json>
lab setup                      # rebuilds the identical environment from uv.lock
lab run experiments\<script>.py
```
Model weights are pinned by commit hash in `data/models.yaml`; the stimulus file is pinned by SHA-256 in each run's `config.json`.
