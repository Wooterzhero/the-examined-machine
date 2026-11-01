"""Model Explorer: a clickable map of every attention head, then the measurements behind the selected one."""

from __future__ import annotations

import numpy as np
import streamlit as st

from milab import explore
from dashboard import charts, common, diagram

DEFAULT = "When Mary and John went to the store, Mary gave a drink to"
MEASURES = {"focus": "focus  (1 − normalised entropy)", "to start": "attention paid to the start marker",
            "previous": "attention paid to the previous token", "self": "attention paid to itself",
            "from last": "strongest attention from the last token"}


def _show(tok: str) -> str:
    return "⟨start⟩" if tok == "<|endoftext|>" else repr(tok)


def _trace(model, text: str):
    key = ("trace", text, common.model_device())
    if st.session_state.get("trace_key") != key:
        with st.spinner("Running one forward pass…"):
            st.session_state["trace"] = explore.run(model, text)
            st.session_state["trace_summaries"] = explore.head_summaries(st.session_state["trace"].patterns)
            st.session_state["trace_key"] = key
    return st.session_state["trace"], st.session_state["trace_summaries"]


def _apply_map_click(event) -> None:
    """A click on the head map selects that head. Runs before the Layer/Head selectboxes exist in this rerun."""
    pts = event.selection.points if event is not None and getattr(event, "selection", None) else []
    if not pts:
        return
    new = (int(round(pts[0]["x"])), int(round(pts[0]["y"])))
    if st.session_state.get("map_last") != new:
        st.session_state["map_last"] = new
        st.session_state["sel_layer"], st.session_state["sel_head"] = new
        st.rerun()


def render() -> None:
    common.title("Model Explorer", "One sentence, one forward pass. Every square on the map is a real attention head; click one to look inside it.")
    model, pin = common.require_model("The map and every panel below measure the live model on your sentence.")
    if model is None:
        cfg = common.snapshot_config()
        if cfg:
            common.label("Architecture, from the pinned configuration")
            st.markdown(diagram.architecture_html(cfg), unsafe_allow_html=True)
            common.source("config", "data/models.yaml · snapshot config.json")
        return

    text = st.text_input("Sentence", value=st.session_state.get("explorer_text", DEFAULT), max_chars=400,
                         help="Up to a few dozen words works best; every token adds a row and a column to the attention maps.")
    if not text.strip():
        st.info("Type a sentence to run a forward pass.")
        return
    st.session_state["explorer_text"] = text
    tr, summaries = _trace(model, text)
    T = tr.n_tokens
    st.session_state.setdefault("sel_layer", 5)
    st.session_state.setdefault("sel_head", 1)
    st.session_state.setdefault("map_measure", "focus")
    layer, head, measure = st.session_state["sel_layer"], st.session_state["sel_head"], st.session_state["map_measure"]

    # ---- the map (drawn first so a click can update the selection before the selectboxes are built) -------------------
    left, right = st.columns([3, 1.1], gap="large")
    with left:
        common.source("live", f"GPT-2 small {pin['revision'][:7]} on {common.model_device()} · {T} tokens")
        event = st.plotly_chart(charts.head_map(summaries[measure], layer, head, measure), width="stretch",
                                on_select="rerun", selection_mode="points", key="head_map")
        _apply_map_click(event)
    with right:
        common.label("Selected head")
        st.selectbox("Layer", list(range(tr.n_layers)), key="sel_layer", format_func=lambda l: f"L{l}")
        st.selectbox("Head", list(range(tr.patterns.shape[1])), key="sel_head", format_func=lambda h: f"H{h}")
        st.selectbox("Colour squares by", list(MEASURES), key="map_measure", format_func=MEASURES.get)
        layer, head = st.session_state["sel_layer"], st.session_state["sel_head"]
        m1, m2 = st.columns(2)
        m1.metric("focus", f"{summaries['focus'][layer, head]:.2f}")
        m2.metric("to start", f"{summaries['to start'][layer, head]:.2f}")
        m3, m4 = st.columns(2)
        m3.metric("previous", f"{summaries['previous'][layer, head]:.2f}")
        m4.metric("from last", f"{summaries['from last'][layer, head]:.2f}")
        common.explain_inline("head_map", "About the map")

    # ---- inside the selected head -----------------------------------------------------------------------------------
    tab_attn, tab_layer, tab_tok, tab_emb, tab_depth = st.tabs([f"Attention · L{layer}H{head}", f"All heads · layer {layer}", "Tokens & predictions", "Embeddings", "Across layers"])

    with tab_attn:
        st.plotly_chart(charts.attention_heatmap(tr.patterns[layer, head], tr.str_tokens, f"L{layer}H{head}: where each token looks"), width="stretch", key="attn_main")
        last = tr.patterns[layer, head, -1]
        k = int(np.argmax(last))
        st.caption(f"From the last token, this head puts {last[k]:.0%} of its attention on position {k} ({_show(tr.str_tokens[k])}).")
        common.explain("attention")

    with tab_layer:
        st.plotly_chart(charts.attention_grid(tr.patterns[layer], tr.str_tokens, layer, highlight=head), width="stretch", key="attn_grid")
        common.explain("heads_grid")

    with tab_tok:
        common.label(f"{T} tokens, including the start marker")
        pos = st.select_slider("Predict the token after…", options=list(range(T)), value=T - 1, format_func=lambda i: f"{i}: {_show(tr.str_tokens[i])}")
        st.markdown(diagram.token_chips(tr.str_tokens, selected=pos), unsafe_allow_html=True)
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            top = tr.top_next(model, pos, 10)
            st.plotly_chart(charts.prob_bars(top, highlight=top[0][0]), width="stretch", key="next_bars")
        with c2:
            st.metric("Most likely next token", repr(top[0][0]), f"{top[0][1]:.1%}", delta_color="off")
            st.caption(f"After position {pos} ({_show(tr.str_tokens[pos])}): the model's probabilities for what comes next.")
            common.explain("tokens", "Tokens")
            common.explain("prediction", "Probabilities")

    with tab_emb:
        choices = [i for i in range(T) if tr.tokens[i] != model.tokenizer.bos_token_id] or list(range(T))
        i = st.selectbox("Token", choices, index=min(2, len(choices) - 1), format_func=lambda i: f"{i}: {_show(tr.str_tokens[i])}")
        vec = explore.token_embedding(model, tr.tokens[i])
        common.label(f"Embedding of {_show(tr.str_tokens[i])} · {len(vec)} numbers, before any context")
        st.plotly_chart(charts.vector_strip(vec), width="stretch", key="emb_strip")
        c1, c2 = st.columns(2, gap="large")
        with c1:
            common.label("Nearest tokens by direction")
            st.plotly_chart(charts.hbar(explore.nearest_tokens(model, tr.tokens[i], 10), "cosine similarity", ".2f"), width="stretch", key="emb_nn")
        with c2:
            common.label("How alike this sentence's tokens are, before context")
            st.plotly_chart(charts.similarity_matrix(explore.embedding_similarity(model, tr.tokens), tr.str_tokens), width="stretch", key="emb_sim")
        common.explain("embedding", "Embeddings")
        common.explain("cosine", "Cosine similarity")

    with tab_depth:
        norms = np.linalg.norm(tr.resid, axis=-1)                 # [L+1, T]
        common.label("Logit lens: when the final answer becomes readable")
        custom = np.array([[f"top guess {tr.lens_top[l][t]!r} ({tr.lens_top_p[l, t]:.0%})" for t in range(T)] for l in range(norms.shape[0])])
        st.plotly_chart(charts.depth_heatmap(
            tr.lens_p_final, tr.str_tokens, "depth", charts.SEQ, zmin=0, zmax=1, customdata=custom,
            hovertemplate="%{y}<br>position %{x}<br>P(final answer) %{z:.3f}<br>%{customdata}<extra></extra>", cbar="P(final)"),
            width="stretch", key="act_lens")
        pos = st.select_slider("Follow one position", options=list(range(T)), value=T - 1,
                               format_func=lambda i: f"{i}: {_show(tr.str_tokens[i])} → {tr.final_top[i]!r}", key="lens_pos")
        c1, c2 = st.columns([3, 2], gap="large")
        with c1:
            st.plotly_chart(charts.simple_line(list(range(norms.shape[0])), tr.lens_p_final[:, pos].tolist(), "residual-stream point (0 = embeddings)", f"P({tr.final_top[pos]!r})"),
                            width="stretch", key="act_lens_line")
        with c2:
            st.markdown(f"Final prediction after {_show(tr.str_tokens[pos])}: **`{tr.final_top[pos]!r}`**. Top guess at each depth:")
            rows = [f"`{l - 1:>2}` → `{tr.lens_top[l][pos]!r}` ({tr.lens_top_p[l, pos]:.0%})" for l in range(norms.shape[0])]
            st.markdown("  \n".join(rows[-6:]))
        common.explain("logit_lens")
        common.label("Size of each token's residual-stream vector, by depth")
        skip_bos = st.checkbox("Set the colour scale without the start marker (its vector is far larger than any word's)", value=True)
        zmax = float(norms[:, 1:].max()) if skip_bos and T > 1 else float(norms.max())
        st.plotly_chart(charts.depth_heatmap(norms, tr.str_tokens, "depth", charts.SEQ, zmin=0, zmax=zmax,
                                             hovertemplate="%{y}<br>position %{x}<br>vector length %{z:.1f}<extra></extra>", cbar="length"),
                        width="stretch", key="act_norm")
        common.explain("residual_stream", "The residual stream")
        common.explain("resid_norm", "Why the first column is so bright")
