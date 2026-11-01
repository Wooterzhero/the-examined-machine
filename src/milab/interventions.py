"""Temporary edits to a forward pass, always alongside a sham control.

A "sham" hook is attached exactly like the real one but changes nothing. If the
sham run differs from the normal run, the comparison is invalid and says so.
The head edit matches the E003 notebook cell: the chosen head's output
(`hook_z`) is set to zero at every position, for one forward pass only. Weights
are never modified.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch


def hook_name(layer: int) -> str:
    return f"blocks.{layer}.attn.hook_z"


def sham(z, hook):
    return z


def make_head_hook(head: int, scale: float = 0.0):
    """scale=0 silences the head (as in the notebook); 0<scale<1 turns it down; >1 turns it up."""
    def edit(z, hook):
        z = z.clone()
        if scale == 0.0:
            z[:, :, head, :] = 0
        else:
            z[:, :, head, :] = z[:, :, head, :] * scale
        return z
    return edit


@dataclass
class Comparison:
    prompt: str
    str_tokens: list[str]
    target: str
    layer: int
    head: int
    scale: float
    p_normal: float
    p_sham: float
    p_edited: float
    top_normal: list[tuple[str, float]]
    top_edited: list[tuple[str, float]]
    sham_identical: bool        # the sham run reproduced the normal logits bit-for-bit

    @property
    def change_pp(self) -> float:
        return (self.p_edited - self.p_normal) * 100


def _top(model, probs: torch.Tensor, k: int) -> list[tuple[str, float]]:
    top = probs.topk(k)
    return [(model.tokenizer.decode(int(i)), float(v)) for v, i in zip(top.values, top.indices)]


def compare_head(model, prompt: str, target: str, layer: int, head: int, scale: float = 0.0, k: int = 10) -> Comparison:
    tokens = model.to_tokens(prompt)
    target_id = model.to_single_token(target)
    name = hook_name(layer)
    with torch.no_grad():
        normal = model(tokens)[0, -1]
        sham_logits = model.run_with_hooks(tokens, fwd_hooks=[(name, sham)])[0, -1]
        edited = model.run_with_hooks(tokens, fwd_hooks=[(name, make_head_hook(head, scale))])[0, -1]
    pn, ps, pe = normal.softmax(-1), sham_logits.softmax(-1), edited.softmax(-1)
    return Comparison(
        prompt=prompt, str_tokens=model.to_str_tokens(prompt), target=target, layer=layer, head=head, scale=scale,
        p_normal=float(pn[target_id]), p_sham=float(ps[target_id]), p_edited=float(pe[target_id]),
        top_normal=_top(model, pn, k), top_edited=_top(model, pe, k),
        sham_identical=bool(torch.equal(normal, sham_logits)),
    )


def layer_sweep(model, prompt: str, target: str, layer: int, scale: float = 0.0) -> list[float]:
    """Change in P(target), in percentage points, when each head of `layer` is edited on its own."""
    tokens = model.to_tokens(prompt)
    target_id = model.to_single_token(target)
    with torch.no_grad():
        base = float(model(tokens)[0, -1].softmax(-1)[target_id])
        out = []
        for h in range(model.cfg.n_heads):
            p = model.run_with_hooks(tokens, fwd_hooks=[(hook_name(layer), make_head_hook(h, scale))])[0, -1].softmax(-1)
            out.append((float(p[target_id]) - base) * 100)
    return out
