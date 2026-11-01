r"""E003 - Silence one attention head (L5H10) and watch the next-token prediction.

The original measurement was made in notebooks/01_first_look_gpt2.ipynb, with a
pre-run prediction written in the cell before it. This script turns that
notebook cell into a formal run: same model loading, same prompt, same hook,
same target token. The notebook's recorded numbers are copied into the run as
`notebook_record` so the two can be compared, and are never overwritten.

Original pre-run prediction (verbatim from the notebook):
    Prediction: John probability decreases
    Reason: Not specified
    Practical effect threshold: 5 percentage points

Records observations only; interpretation in journal/E003_head_ablation.md.
Run with:  lab run experiments\E003_head_ablation.py
"""

from __future__ import annotations

import json
import sys

import plotly.graph_objects as go
import torch

from milab import interventions, models, records, repro, runlog

PROMPT = "When Mary and John went to the store, Mary gave a drink to"
TARGET = " John"
LAYER, HEAD = 5, 10


def main() -> int:
    repro.set_seed(0)
    notebook = records.e003_notebook_record()
    cfg = {
        "model": "gpt2", "processing": True,              # notebook used models.load_gpt2() defaults
        "prompt": PROMPT, "target_token": TARGET, "layer": LAYER, "head": HEAD,
        "hook": interventions.hook_name(LAYER), "edit": "set head output to zero at every position",
        "control": "sham hook that returns its input unchanged",
        "prediction_verbatim": notebook["prediction_text"] if notebook else None,
        "notebook_record": notebook,
        "effect_threshold_pp": 5.0,
    }
    run = runlog.Run("E003_head_ablation", cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pin = models.load_gpt2(device=device)
    run.log(model_revision=pin["revision"], device=device)

    cmp = interventions.compare_head(model, PROMPT, TARGET, LAYER, HEAD, scale=0.0, k=10)
    sweep = interventions.layer_sweep(model, PROMPT, TARGET, LAYER)      # extra: not part of the notebook

    # --- figures -----------------------------------------------------------------
    conds = ["normal", "sham control", "head silenced"]
    fig1 = go.Figure()
    if notebook:
        fig1.add_bar(name="notebook record (original)", x=conds, marker_color="#eb6834",
                     y=[notebook["p_normal_pct"], notebook["p_sham_pct"], notebook["p_ablated_pct"]])
    fig1.add_bar(name="this run (reproduction)", x=conds, marker_color="#2a78d6",
                 y=[cmp.p_normal * 100, cmp.p_sham * 100, cmp.p_edited * 100])
    fig1.update_layout(title=f"P({TARGET!r}) after the prompt, L{LAYER}H{HEAD} silenced vs normal",
                       yaxis_title="probability (%)", barmode="group", template="plotly_white", height=450)
    run.save_figure(fig1, "fig1_notebook_vs_reproduction")
    fig2 = go.Figure(go.Bar(x=[f"H{h}" for h in range(len(sweep))], y=sweep, marker_color="#2a78d6"))
    fig2.update_layout(title=f"Change in P({TARGET!r}) when each layer-{LAYER} head is silenced alone (extra measurement)",
                       xaxis_title="head", yaxis_title="change (percentage points)", template="plotly_white", height=420)
    run.save_figure(fig2, "fig2_layer5_sweep")

    # --- observations --------------------------------------------------------------
    obs = {
        "p_normal": round(cmp.p_normal, 6), "p_sham": round(cmp.p_sham, 6), "p_edited": round(cmp.p_edited, 6),
        "change_pp": round(cmp.change_pp, 4),
        "sham_identical_to_normal": cmp.sham_identical,
        "direction": "increase" if cmp.change_pp > 0 else "decrease" if cmp.change_pp < 0 else "none",
        "exceeds_threshold": abs(cmp.change_pp) >= cfg["effect_threshold_pp"],
        "matches_prediction_direction": cmp.change_pp < 0,
        "top10_normal": [[t, round(p, 4)] for t, p in cmp.top_normal],
        "top10_edited": [[t, round(p, 4)] for t, p in cmp.top_edited],
        "notebook_record_pct": {k: notebook[k] for k in ("p_normal_pct", "p_sham_pct", "p_ablated_pct", "change_pp")} if notebook else None,
        "reproduces_notebook_within_0.01pp": (
            abs(cmp.p_normal * 100 - notebook["p_normal_pct"]) < 0.01 and abs(cmp.p_edited * 100 - notebook["p_ablated_pct"]) < 0.01
        ) if notebook else None,
        "extra_layer5_sweep_change_pp": [round(x, 4) for x in sweep],
    }
    run.log(**obs)
    run.finish(obs)
    print(json.dumps(obs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
