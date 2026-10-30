r"""E001 - Reproduce induction heads in GPT-2 small (calibration experiment).

Known result (Olsson et al. 2022; TransformerLens demos): GPT-2 small has
"induction heads" in layers 5-7. Given a repeated random token sequence
[A B C ... A B C ...], at the second copy of a token they attend back to the
token that FOLLOWED its first occurrence, which lets the model predict the
repeat. Commonly cited examples: L5H1, L5H5, L6H9, L7H2, L7H10.

Before trusting our tools on new questions we check they recover this.
Records observations only; interpretation in journal/E001_induction_heads.md.

Run with:  lab run experiments\E001_induction_heads.py
"""

from __future__ import annotations

import json
import sys

import plotly.graph_objects as go
import torch

from milab import models, repro, runlog


def heatmap(scores: torch.Tensor, title: str, zmax: float = 1.0) -> go.Figure:
    z = scores.cpu().numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=[f"H{h}" for h in range(z.shape[1])], y=[f"L{l}" for l in range(z.shape[0])],
        zmin=0, zmax=zmax, colorscale="Viridis",
        hovertemplate="layer %{y} · head %{x}<br>score %{z:.3f}<extra></extra>",
    ))
    fig.update_layout(title=title, xaxis_title="head", yaxis_title="layer", yaxis_autorange="reversed",
                      template="plotly_white", height=520)
    return fig


def main() -> int:
    repro.set_seed(0)
    cfg = {"model": "gpt2", "seq_len": 50, "batch": 10, "vocab_min": 1000, "vocab_max": 20000,
           "seed": 0, "induction_threshold": 0.5}
    run = runlog.Run("E001_induction_heads", cfg)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, pin = models.load_gpt2(device=device)
    S, B = cfg["seq_len"], cfg["batch"]

    # Repeated random tokens: [BOS, r_1..r_S, r_1..r_S]
    g = torch.Generator().manual_seed(cfg["seed"])
    rand = torch.randint(cfg["vocab_min"], cfg["vocab_max"], (B, S), generator=g)
    bos = torch.full((B, 1), model.tokenizer.bos_token_id)
    tokens = torch.cat([bos, rand, rand], dim=1).to(device)            # [B, 1+2S]

    with torch.no_grad():
        loss_per_tok = model(tokens, return_type="loss", loss_per_token=True)   # [B, 2S]
        _, cache = model.run_with_cache(tokens, names_filter=lambda n: n.endswith("hook_pattern"))

    # Position p predicts token p+1: indices 0..S-1 cover the first copy, S..2S-1 the second.
    loss_first = loss_per_tok[:, :S].mean().item()
    loss_second = loss_per_tok[:, S:].mean().item()
    loss_curve = loss_per_tok.mean(0).cpu().tolist()

    L, H = model.cfg.n_layers, model.cfg.n_heads
    induction = torch.zeros(L, H)
    prev_tok = torch.zeros(L, H)
    for layer in range(L):
        pat = cache["pattern", layer]                                   # [B, H, Q, K]
        # Second-copy query q = S+i holds token r_i; the induction target is position i+1 = q-(S-1).
        diag = pat.diagonal(offset=-(S - 1), dim1=-2, dim2=-1)         # [B, H, S+2]
        induction[layer] = diag[:, :, -S:].mean(dim=(0, 2))             # queries S+1..2S
        prev_tok[layer] = pat.diagonal(offset=-1, dim1=-2, dim2=-1)[:, :, 1:].mean(dim=(0, 2))

    thr = cfg["induction_threshold"]
    ind_heads = [(l, h, round(induction[l, h].item(), 3)) for l in range(L) for h in range(H) if induction[l, h] > thr]
    top_l, top_h = divmod(int(induction.argmax()), H)

    # --- figures -----------------------------------------------------------------
    run.save_figure(heatmap(induction, "Induction score per head (attention to token after first occurrence)"), "fig1_induction_scores")
    run.save_figure(heatmap(prev_tok, "Previous-token score per head"), "fig2_prev_token_scores")
    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(y=loss_curve, mode="lines", name="loss"))
    fig3.add_vline(x=S - 0.5, line_dash="dash", annotation_text="repeat starts")
    fig3.update_layout(title="Per-position next-token loss, averaged over batch", xaxis_title="position",
                       yaxis_title="cross-entropy (nats)", template="plotly_white")
    run.save_figure(fig3, "fig3_loss_by_position")
    try:
        import circuitsvis as cv
        str_toks = model.to_str_tokens(tokens[0])
        html = cv.attention.attention_patterns(tokens=str_toks, attention=cache["pattern", top_l][0].cpu())
        (run.dir / f"fig4_attention_L{top_l}_all_heads.html").write_text(str(html), encoding="utf-8")
    except Exception as e:  # visualisation is optional; record why if it fails
        run.log(circuitsvis_error=repr(e))

    obs = {
        "model_revision": pin["revision"],
        "n_layers": L, "n_heads": H,
        "loss_first_copy": round(loss_first, 4),
        "loss_second_copy": round(loss_second, 4),
        "induction_heads_above_threshold": [f"L{l}H{h} ({s})" for l, h, s in ind_heads],
        "top_induction_head": f"L{top_l}H{top_h}",
        "top_induction_score": round(induction.max().item(), 4),
        "prev_token_heads_above_0.5": [f"L{l}H{h} ({prev_tok[l, h]:.3f})" for l in range(L) for h in range(H) if prev_tok[l, h] > 0.5],
        "known_heads_scores": {k: round(induction[l, h].item(), 3) for k, (l, h) in
                               {"L5H1": (5, 1), "L5H5": (5, 5), "L6H9": (6, 9), "L7H2": (7, 2), "L7H10": (7, 10)}.items()},
    }
    run.save_json("induction_scores", induction.tolist())
    run.log(**obs)
    run.finish(obs)
    print(json.dumps(obs, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
