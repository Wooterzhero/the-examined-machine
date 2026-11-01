"""GPT-2 small as a plain HTML diagram (numbers from the model configuration) and token chips."""

from __future__ import annotations

import html

from dashboard.style import BORDER, CYAN, ELEVATED, INK, MUTED, PANEL, TEAL

AMBER, VIOLET = "#F0A35E", "#9085E9"


def _box(title: str, body: str, accent: str = CYAN, width: str = "auto") -> str:
    return (f'<div style="border:1px solid {BORDER};border-top:2px solid {accent};border-radius:6px;padding:9px 11px;'
            f'background:{PANEL};min-width:118px;width:{width}">'
            f'<div style="font-weight:600;font-size:12.5px;color:{INK}">{html.escape(title)}</div>'
            f'<div style="font-size:11.5px;color:{MUTED};margin-top:3px;line-height:1.4">{body}</div></div>')


def _arrow() -> str:
    return f'<div style="color:{MUTED};font-size:16px;align-self:center;padding:0 2px">→</div>'


def architecture_html(cfg: dict) -> str:
    """cfg keys: n_layers, n_heads, d_model, d_head, d_mlp, n_ctx, d_vocab, n_params (optional)."""
    L, H, d, dh, dm, ctx, V = (cfg[k] for k in ("n_layers", "n_heads", "d_model", "d_head", "d_mlp", "n_ctx", "d_vocab"))
    block = (
        f'<div style="border:1px dashed {BORDER};border-radius:8px;padding:9px 11px;background:{ELEVATED}">'
        f'<div style="font-size:11.5px;color:{MUTED};margin-bottom:6px"><b style="color:{INK}">one block</b> · repeated <b style="color:{INK}">{L}×</b>, each adding to the residual stream</div>'
        f'<div style="display:flex;gap:8px;flex-wrap:wrap">'
        + _box("Attention", f"{H} heads × {dh} dims<br>each head reads earlier tokens", CYAN)
        + _arrow()
        + _box("MLP", f"{d} → {dm:,} → {d}<br>per-token processing", AMBER)
        + "</div></div>"
    )
    note = ""
    if cfg.get("n_params"):
        note = f'{cfg["n_params"]:,} parameters'
        if cfg["n_params"] > 150_000_000:
            note += (" as loaded by TransformerLens, which keeps the output embedding as a separate copy; "
                     "the checkpoint shares it with the input embedding, giving the usual 124,439,808")
        note += "."
    return (
        '<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:stretch">'
        + _box("Text", "split into tokens", MUTED)
        + _arrow()
        + _box("Token embedding", f"{V:,} tokens × {d} dims<br>+ position (up to {ctx:,})", VIOLET)
        + _arrow()
        + f'<div style="flex:1;min-width:300px">{block}</div>'
        + _arrow()
        + _box("Unembedding", f"final LayerNorm, then<br>{d} dims → {V:,} scores", TEAL)
        + _arrow()
        + _box("Next token", "softmax → probabilities", MUTED)
        + "</div>"
        + f'<div style="margin-top:8px;height:4px;border-radius:2px;background:linear-gradient(90deg,{BORDER},{CYAN})"></div>'
        + f'<div style="font-size:11.5px;color:{MUTED};margin-top:4px">The <b style="color:{INK}">residual stream</b>: one {d}-number vector per token, carried through every block. {note}</div>'
    )


def token_chips(tokens: list[str], selected: int | None = None) -> str:
    chips = []
    for i, t in enumerate(tokens):
        shown = "⟨start⟩" if t == "<|endoftext|>" else t.replace(" ", "␣")
        cls = "lab-chip sel" if i == selected else "lab-chip"
        chips.append(f'<span class="{cls}" title="position {i}">{html.escape(shown)}<sup>{i}</sup></span>')
    return '<div style="line-height:2.1">' + "".join(chips) + "</div>"
