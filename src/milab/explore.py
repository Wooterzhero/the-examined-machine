"""Live measurements from one forward pass, for the dashboard's Model Explorer.

Everything returned here is read straight off the model: token ids, attention
patterns, the residual stream, next-token probabilities and the logit lens.
Nothing is estimated or made up; if a quantity is not computed it is absent.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Trace:
    text: str
    tokens: list[int]
    str_tokens: list[str]
    patterns: np.ndarray        # [L, H, T, T]  attention from query (row) to key (column)
    resid: np.ndarray           # [L+1, T, d]   residual stream: 0 = embeddings, k = after block k-1 (no LayerNorm)
    next_probs: np.ndarray      # [T, V]        next-token probabilities at every position
    lens_p_final: np.ndarray    # [L+1, T]      logit lens: probability of the final top token, by depth
    lens_top: list[list[str]]   # [L+1][T]      logit lens: top token at each depth
    lens_top_p: np.ndarray      # [L+1, T]
    final_top: list[str]        # [T]           the model's final top prediction at each position

    @property
    def n_layers(self) -> int:
        return self.patterns.shape[0]

    @property
    def n_tokens(self) -> int:
        return len(self.tokens)

    def top_next(self, model, position: int = -1, k: int = 10) -> list[tuple[str, float]]:
        p = torch.from_numpy(self.next_probs[position])
        top = p.topk(k)
        return [(model.tokenizer.decode(i), float(v)) for v, i in zip(top.values, top.indices)]


def run(model, text: str) -> Trace:
    """One forward pass with a full activation cache, reduced to plain arrays."""
    tokens = model.to_tokens(text)                                  # [1, T]
    T = tokens.shape[1]
    with torch.no_grad():
        logits, cache = model.run_with_cache(tokens)
        probs = logits[0].softmax(-1)                               # [T, V]
        final_top = probs.argmax(-1)                                # [T]
        resid_ln = cache.accumulated_resid(layer=-1, incl_mid=False, apply_ln=True)[:, 0]   # [L+1, T, d]
        lens = (resid_ln @ model.W_U + model.b_U).softmax(-1)       # [L+1, T, V]
        p_final = lens[:, torch.arange(T), final_top]               # [L+1, T]
        lens_top_p, lens_top_id = lens.max(-1)
        resid = cache.accumulated_resid(layer=-1, incl_mid=False, apply_ln=False)[:, 0]
        patterns = torch.stack([cache["pattern", l][0] for l in range(model.cfg.n_layers)])
    decode = model.tokenizer.decode
    trace = Trace(
        text=text,
        tokens=tokens[0].tolist(),
        str_tokens=model.to_str_tokens(text),
        patterns=patterns.float().cpu().numpy(),
        resid=resid.float().cpu().numpy(),
        next_probs=probs.float().cpu().numpy(),
        lens_p_final=p_final.float().cpu().numpy(),
        lens_top=[[decode(int(i)) for i in row] for row in lens_top_id.cpu()],
        lens_top_p=lens_top_p.float().cpu().numpy(),
        final_top=[decode(int(i)) for i in final_top.cpu()],
    )
    del cache, lens
    return trace


def head_summaries(patterns: np.ndarray) -> dict[str, np.ndarray]:
    """One number per head for the current sentence, each in [0, 1], computed from the attention patterns.

    Query position 0 (the start marker) is skipped: it can only attend to itself.
        focus       1 − mean normalised entropy of the attention row (1 = always one token, 0 = spread evenly)
        to start    mean attention paid to the start marker
        previous    mean attention paid to the token just before the query
        self        mean attention paid to the query token itself
        from last   attention from the final token to the token it attends most
    """
    L, H, T, _ = patterns.shape
    if T < 2:
        z = np.zeros((L, H))
        return {"focus": z, "to start": z, "previous": z, "self": z, "from last": z}
    focus, bos, prev, self_ = [], [], [], []
    for q in range(1, T):
        p = patterns[:, :, q, :q + 1]
        ent = -(p * np.log(p + 1e-12)).sum(-1) / np.log(q + 1)
        focus.append(1 - ent)
        bos.append(patterns[:, :, q, 0])
        prev.append(patterns[:, :, q, q - 1])
        self_.append(patterns[:, :, q, q])
    return {"focus": np.clip(np.mean(focus, 0), 0, 1), "to start": np.mean(bos, 0), "previous": np.mean(prev, 0),
            "self": np.mean(self_, 0), "from last": patterns[:, :, T - 1, :].max(-1)}


def architecture(model) -> dict:
    cfg = model.cfg
    return {"n_layers": cfg.n_layers, "n_heads": cfg.n_heads, "d_model": cfg.d_model, "d_head": cfg.d_head,
            "d_mlp": cfg.d_mlp, "n_ctx": cfg.n_ctx, "d_vocab": cfg.d_vocab,
            "n_params": int(sum(p.numel() for p in model.parameters())), "device": str(cfg.device)}


def token_embedding(model, token_id: int) -> np.ndarray:
    return model.W_E[token_id].detach().float().cpu().numpy()


def nearest_tokens(model, token_id: int, k: int = 10) -> list[tuple[str, float]]:
    """Tokens whose embedding vector points in the most similar direction (cosine similarity)."""
    E = model.W_E.detach()
    v = E[token_id]
    cos = (E @ v) / (E.norm(dim=1) * v.norm() + 1e-8)
    top = cos.topk(k + 1)
    return [(model.tokenizer.decode(int(i)), float(c)) for c, i in zip(top.values, top.indices) if int(i) != token_id][:k]


def embedding_similarity(model, token_ids: list[int]) -> np.ndarray:
    E = model.W_E.detach()[token_ids].float()
    E = E / (E.norm(dim=1, keepdim=True) + 1e-8)
    return (E @ E.T).cpu().numpy()
