r"""Generate notebooks/01_first_look_gpt2.ipynb from code, then execute it.

Notebooks are generated from this script so the source is diff-able and the
executed copy (with outputs) is reproducible:

    lab run notebooks\build_notebooks.py          # writes + executes the notebook
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).resolve().parent


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


CELLS = [
    md("""
# 01 · First look inside GPT-2 small

This notebook is an *exploration* (ideas, not evidence). Hard claims belong in
`experiments/` + `journal/`. Start the lab with `lab start`; stop it with `lab stop`.

What we do here:
1. load the pinned GPT-2 small through TransformerLens,
2. see how text becomes tokens and what the model predicts next,
3. look at attention patterns interactively (CircuitsVis),
4. apply the *logit lens*: what would the model predict if it stopped at layer *k*?
"""),
    code("""
import torch, plotly.graph_objects as go
from milab import models, repro

repro.set_seed(0)
model, pin = models.load_gpt2()          # loads offline from the pinned revision
cfg = model.cfg
print(f"revision {pin['revision'][:12]}  |  layers {cfg.n_layers}  heads {cfg.n_heads}  d_model {cfg.d_model}  "
      f"vocab {cfg.d_vocab}  context {cfg.n_ctx}  |  device {cfg.device}")
"""),
    md("""
## Tokens
The model never sees letters, only integer ids for sub-word pieces. Spaces are
part of a token (shown as `Ġ` / a leading space). TransformerLens prepends a
`<|endoftext|>` "BOS" token: it gives position 0 something to attend to.
"""),
    code("""
text = "When Mary and John went to the store, John gave a drink to"
tokens = model.to_tokens(text)                       # shape [1, n_tokens]
str_tokens = model.to_str_tokens(text)
print(len(str_tokens), "tokens:", str_tokens)
"""),
    code("""
logits, cache = model.run_with_cache(tokens)
probs = logits[0, -1].softmax(-1)                    # next-token distribution at the last position
top = probs.topk(8)
for p, i in zip(top.values, top.indices):
    print(f"{p.item():6.1%}  {model.tokenizer.decode(i)!r}")
"""),
    md("""
## Attention patterns
Each head decides, for every position, how much to "read" from each earlier
position. Rows = the token being processed (query), columns = where it looks
(key). Hover to see weights; use the dropdown to switch heads. Layer 5 is where
E001 found the strongest induction heads.
"""),
    code("""
import circuitsvis as cv
layer = 5
cv.attention.attention_patterns(tokens=str_tokens, attention=cache["pattern", layer][0].cpu())
"""),
    md("""
## Logit lens
The residual stream at every layer lives in the same space as the final output,
so we can apply the final LayerNorm + unembedding to *intermediate* layers and
ask what the model "would say" at that depth. Early layers usually predict
frequent tokens; the real answer emerges late. This is a heuristic, not a proof
of what the layer computes.
"""),
    code("""
# accumulated residual stream after each layer, at the last position, with ln_final applied
resid = cache.accumulated_resid(layer=-1, incl_mid=False, apply_ln=True, pos_slice=-1)   # [n_layers+1, batch, d_model]
lens_logits = resid @ model.W_U + model.b_U                                              # [n_layers+1, batch, vocab]
lens_logprobs = lens_logits.log_softmax(-1)[:, 0]                                        # [n_layers+1, vocab]
final_top = logits[0, -1].argmax().item()
rows = []
for k in range(lens_logprobs.shape[0]):
    top_k = lens_logprobs[k].argmax().item()
    rows.append((k, model.tokenizer.decode(top_k), lens_logprobs[k, final_top].exp().item()))
for k, tok, p in rows:
    print(f"after layer {k-1:2d}: top={tok!r:12}  P(final answer {model.tokenizer.decode(final_top)!r}) = {p:.3f}")
fig = go.Figure(go.Scatter(x=[r[0] for r in rows], y=[r[2] for r in rows], mode="lines+markers"))
fig.update_layout(title=f"Logit lens: probability of the final answer {model.tokenizer.decode(final_top)!r} by depth",
                  xaxis_title="residual-stream point (0 = embeddings, k = after layer k-1)", yaxis_title="probability",
                  template="plotly_white")
fig
"""),
    md("""
## Where next
* `experiments/E001_induction_heads.py` reproduces a known result (induction heads) as a tool check.
* `experiments/E002_emotion_probe.py` is the first emotion-vs-neutral experiment; see `journal/` for
  the pre-registered predictions and the separation of observations from interpretation.
* Run folders under `runs/` hold interactive figures (`*.html`) and the exact environment used.
"""),
]


def main() -> int:
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"]["kernelspec"] = {"name": "python3", "display_name": "Python 3 (milab)", "language": "python"}
    out = HERE / "01_first_look_gpt2.ipynb"
    nbf.write(nb, out)
    print(f"wrote {out}")
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "--inplace",
           "--ExecutePreprocessor.timeout=600", str(out)]
    print("executing:", " ".join(cmd[2:]))
    return subprocess.call(cmd)


if __name__ == "__main__":
    sys.exit(main())
