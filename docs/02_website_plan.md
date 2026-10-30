# 02 — Research website: planning notes (not built yet)

Purpose: a personal site that publishes *selected* experiments, explains the
methods in plain language, and documents the journey of learning mechanistic
interpretability, AI safety and philosophy. Audience: curious readers, other
beginners, and future collaborators/employers. Nothing from `runs/` or the lab
data folder is published automatically; every post is a deliberate, edited
selection.

## What the site should do (candidate features, ranked)
1. **Experiment write-ups** — one page per experiment, following the journal structure: question → hypothesis (pre-registered) → method → observations → interpretation → what's next. Interactive Plotly/CircuitsVis figures embedded from the run folder, each with a one-line "how to read this" caption.
2. **Methods explainers** — short, standalone pages: what a residual stream is, what a probe shows (and doesn't), induction heads, SAEs, activation patching. Written once, linked from every write-up.
3. **Learning log** — dated entries: what I read, what confused me, what clicked. Honest about mistakes (e.g. E002's "beyond lexical" claim being confounded by vocabulary).
4. **Reading & philosophy notes** — book/paper notes with the question each one answers for the project (interpretability, AI safety, philosophy of mind/science).
5. **Reproducibility box** on every experiment page: model + revision hash, stimulus SHA-256, git commit, `uv.lock` hash, hardware. Link to the GitHub repo.
6. **Lab status page** (optional, later) — a static "what exists / what's planned" roadmap by phase.
7. **RSS feed + search** — cheap with a static generator; worth having from day one.

## Architecture options
| Option | Pros | Cons | Fit |
|---|---|---|---|
| **Static site generator (Astro, Hugo, Zola, Quarto)** hosted on GitHub Pages / Cloudflare Pages / Netlify | Free, fast, no server, Markdown-native, git-backed; Plotly HTML embeds as iframes or inline | Some setup; interactive widgets must be pre-rendered | **Recommended.** Quarto is attractive because it renders Jupyter notebooks + Markdown directly with figure embedding; Astro if we want more design control |
| Jupyter Book / MyST | Executes notebooks into a book-like site; great for methods explainers | Less "blog"-like; heavier toolchain | Good for a methods section only |
| Hosted blog platform (Substack, Ghost, Bear) | Zero maintenance | Poor fit for interactive figures and code; content not in git | Not recommended for the experiment pages |

Proposed shape (if static generator):
```
site/                      separate repo or /site in this repo
├── content/
│   ├── experiments/E00x-*.md     written from journal/ entries, edited for readers
│   ├── methods/*.md
│   ├── log/YYYY-MM-DD-*.md
│   └── reading/*.md
├── static/figures/<run-id>/*.html   copied explicitly by a small `publish_run.py` script
└── (generator config, theme)
```
A `publish_run.py` script would copy chosen figures + `summary.json` from a run
folder into the site, so what is published is traceable to a run id and nothing
is uploaded by accident.

## Decisions to make tomorrow
- Generator (Quarto vs Astro), hosting (GitHub Pages is the least setup), domain name.
- Public vs unlisted while it is rough; license for text (e.g. CC BY) and code (e.g. MIT).
- Tone: first-person learning narrative vs. neutral lab-report voice (or both: a "log" section and an "experiments" section).
- What is explicitly *not* published: raw activations, model weights, anything from the non-synced data folder, personal details.
