"""Plotly figures for the dashboard: one dark visual language throughout.

Colour does a job or it is not used. Cyan marks the selected or primary measurement;
a single cyan ramp carries magnitude; teal / red / grey carry positive / negative /
negligible effects, always next to a text label. Other hues appear only where series
must be told apart, in a fixed order. Thin marks, hairline grid, hover on everything.
Token axes use numeric positions with tick text, so repeated tokens never collapse.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from dashboard.style import BORDER, CYAN, ELEVATED, INK, MUTED, PANEL, TEAL

# Multi-series identity colours: the validated dark categorical slots (blue, orange, aqua, yellow, magenta, violet).
# Cyan and teal are kept out of this list: cyan marks selection and single measurements, teal marks positive effects.
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET, RED, AMBER = "#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9", "#e66767", "#F0A35E"
SERIES = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, VIOLET]
SEQ = [[0.0, PANEL], [0.25, "#27475A"], [0.5, "#3A8597"], [0.75, CYAN], [1.0, "#D5F3F8"]]
DIV = [[0.0, CYAN], [0.5, ELEVATED], [1.0, AMBER]]            # signed values: cyan below zero, amber above, surface at zero
POS, NEG, NEUTRAL = TEAL, RED, MUTED
EMOTION = {"joy": YELLOW, "sadness": BLUE, "anger": RED, "fear": VIOLET, "neutral": MUTED}   # fixed identity, as in E002
FONT = "'Segoe UI Variable Text', 'Segoe UI', Inter, system-ui, sans-serif"
MONO = "'Cascadia Mono', Consolas, ui-monospace, monospace"
TRANSPARENT = "rgba(0,0,0,0)"


def _finish(fig: go.Figure, height: int, title: str | None = None) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, title=dict(text=title, font=dict(size=14, color=INK)) if title else None,
        font=dict(family=FONT, color=INK, size=12), paper_bgcolor=TRANSPARENT, plot_bgcolor=PANEL,
        margin=dict(l=52, r=20, t=48 if title else 20, b=48),
        hoverlabel=dict(bgcolor=ELEVATED, bordercolor=BORDER, font=dict(family=MONO, color=INK, size=12)),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="left", x=0, font=dict(color=MUTED, size=11), bgcolor=TRANSPARENT),
        modebar=dict(bgcolor=TRANSPARENT, color=MUTED, activecolor=CYAN),
    )
    fig.update_xaxes(gridcolor=BORDER, linecolor=BORDER, zeroline=False, tickfont=dict(color=MUTED, family=MONO, size=11), title_font=dict(color=MUTED, size=11))
    fig.update_yaxes(gridcolor=BORDER, linecolor=BORDER, zeroline=False, tickfont=dict(color=MUTED, family=MONO, size=11), title_font=dict(color=MUTED, size=11))
    return fig


def _cbar(title: str = "") -> dict:
    return dict(title=dict(text=title, font=dict(color=MUTED, size=11)), thickness=8, outlinewidth=0, tickfont=dict(color=MUTED, family=MONO, size=10), len=0.9)


def _label(t: str) -> str:
    return t.replace("<|endoftext|>", "⟨start⟩").replace(" ", "␣")


def _token_axis(fig: go.Figure, tokens: list[str], axis: str, reverse: bool = False) -> None:
    kw = dict(tickmode="array", tickvals=list(range(len(tokens))), ticktext=[_label(t) for t in tokens], showgrid=False)
    if axis == "x":
        fig.update_xaxes(tickangle=-45, **kw)
    else:
        fig.update_yaxes(autorange="reversed" if reverse else True, **kw)


# ----------------------------------------------------------------------------- architecture map
def head_map(values: np.ndarray, sel_layer: int, sel_head: int, measure: str, height: int = 430) -> go.Figure:
    """12 layers × 12 heads; every square is one head, coloured by a measurement on the current sentence."""
    L, H = values.shape
    xs = np.repeat(np.arange(L), H)
    ys = np.tile(np.arange(H), L)
    vals = values[xs, ys]
    sel = (xs == sel_layer) & (ys == sel_head)
    fig = go.Figure(go.Scatter(
        x=xs, y=ys, mode="markers",
        marker=dict(symbol="square", size=24, color=vals, colorscale=SEQ, cmin=0, cmax=1, colorbar=_cbar(measure),
                    line=dict(color=np.where(sel, CYAN, PANEL), width=np.where(sel, 3, 1))),
        customdata=np.stack([xs, ys, vals], axis=1),
        hovertemplate="L%{customdata[0]}H%{customdata[1]}<br>" + measure + " %{customdata[2]:.3f}<extra></extra>",
        selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)),   # a click selects; nothing fades
    ))
    fig.add_shape(type="rect", x0=sel_layer - 0.5, x1=sel_layer + 0.5, y0=-0.5, y1=H - 0.5, line=dict(color=CYAN, width=1, dash="dot"), fillcolor="rgba(100,199,216,0.06)")
    fig.update_xaxes(tickmode="array", tickvals=list(range(L)), ticktext=[f"L{l}" for l in range(L)], showgrid=False, title="layer  (depth increases left → right)", range=[-0.7, L - 0.3])
    fig.update_yaxes(tickmode="array", tickvals=list(range(H)), ticktext=[f"H{h}" for h in range(H)], showgrid=False, autorange="reversed", title="head", range=[H - 0.3, -0.7])
    return _finish(fig, height)      # click behaviour is set by Streamlit's on_select, not here


# ----------------------------------------------------------------------------- attention
def attention_heatmap(pattern: np.ndarray, tokens: list[str], title: str | None = None, height: int = 520) -> go.Figure:
    T = len(tokens)
    fig = go.Figure(go.Heatmap(
        z=pattern, x=list(range(T)), y=list(range(T)), zmin=0, zmax=1, colorscale=SEQ, colorbar=_cbar("weight"),
        customdata=np.array([[f"{_label(tokens[q])} → {_label(tokens[k])}" for k in range(T)] for q in range(T)]),
        hovertemplate="%{customdata}<br>attention %{z:.3f}<extra></extra>", xgap=1, ygap=1,
    ))
    _token_axis(fig, tokens, "x")
    _token_axis(fig, tokens, "y", reverse=True)
    fig.update_xaxes(title="looks at (key)")
    fig.update_yaxes(title="token being processed (query)")
    return _finish(fig, height, title)


def attention_grid(patterns: np.ndarray, tokens: list[str], layer: int, highlight: int | None = None) -> go.Figure:
    H = patterns.shape[0]
    cols = 4
    rows = int(np.ceil(H / cols))
    fig = make_subplots(rows=rows, cols=cols, horizontal_spacing=0.03, vertical_spacing=0.09,
                        subplot_titles=[f"L{layer}H{h}" for h in range(H)])
    for h in range(H):
        r, c = divmod(h, cols)
        fig.add_trace(go.Heatmap(z=patterns[h], zmin=0, zmax=1, colorscale=SEQ, showscale=False,
                                 hovertemplate=f"L{layer}H{h}<br>query %{{y}} → key %{{x}}<br>attention %{{z:.3f}}<extra></extra>"),
                      row=r + 1, col=c + 1)
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, autorange="reversed")
    for i, ann in enumerate(fig.layout.annotations):
        ann.font = dict(size=11, color=CYAN if i == highlight else MUTED, family=MONO)
    if highlight is not None:
        r, c = divmod(highlight, cols)
        fig.add_shape(type="rect", xref=f"x{highlight + 1 if highlight else ''} domain", yref=f"y{highlight + 1 if highlight else ''} domain",
                      x0=0, x1=1, y0=0, y1=1, line=dict(color=CYAN, width=2))
    return _finish(fig, 165 * rows + 40)


# ----------------------------------------------------------------------------- bars
def hbar(items: list[tuple[str, float]], xlab: str, fmt: str = ".2f", color: str = CYAN, highlight: str | None = None, height: int = 360) -> go.Figure:
    labels = [repr(t) for t, _ in items][::-1]
    values = [v for _, v in items][::-1]
    colors = [CYAN if (highlight is not None and t == repr(highlight)) else color for t in labels]
    fig = go.Figure(go.Bar(x=values, y=labels, orientation="h", marker_color=colors, marker_line_width=0,
                           text=[format(v, fmt) for v in values], textposition="outside", cliponaxis=False,
                           textfont=dict(color=INK, family=MONO, size=11), hovertemplate="%{y}: %{x:" + fmt + "}<extra></extra>"))
    lo = min(0.0, min(values) * 1.1) if values else 0.0
    fig.update_xaxes(title=xlab, range=[lo, max(values) * 1.28 if values else 1])
    fig.update_yaxes(tickfont=dict(family=MONO, color=INK, size=11))
    fig.update_layout(bargap=0.38)
    return _finish(fig, height)


def prob_bars(items: list[tuple[str, float]], highlight: str | None = None, height: int = 360) -> go.Figure:
    fig = hbar(items, "probability", ".1%", color="#3A8597", highlight=highlight, height=height)
    fig.update_xaxes(tickformat=".0%")
    return fig


def compare_prob_bars(top_a: list[tuple[str, float]], top_b: list[tuple[str, float]], name_a: str, name_b: str,
                      target: str | None = None, k: int = 8, height: int = 400) -> go.Figure:
    da, db = dict(top_a), dict(top_b)
    order = [t for t, _ in sorted({**db, **da}.items(), key=lambda kv: -max(da.get(kv[0], 0), db.get(kv[0], 0)))][:k][::-1]
    fig = go.Figure()
    for name, d, color in ((name_a, da, MUTED), (name_b, db, CYAN)):
        fig.add_bar(name=name, y=[repr(t) for t in order], x=[d.get(t, 0.0) for t in order], orientation="h",
                    marker_color=color, marker_line_width=0, hovertemplate=f"{name}<br>%{{y}}: %{{x:.2%}}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(title="probability", tickformat=".0%")
    fig.update_yaxes(tickfont=dict(family=MONO, color=INK, size=11))
    if target is not None and target in order:
        fig.add_annotation(x=0, y=repr(target), text="target ▸", showarrow=False, xanchor="right", xshift=-4, font=dict(color=CYAN, size=10, family=MONO))
    return _finish(fig, height)


def delta_bars(values: list[float], labels: list[str], highlight: int | None, ylab: str, negligible: float = 1.0, height: int = 360) -> go.Figure:
    """Signed effects: teal above +negligible, red below −negligible, grey in between; the highlighted bar gets a cyan outline."""
    colors = [POS if v > negligible else NEG if v < -negligible else NEUTRAL for v in values]
    lines = [dict(color=CYAN, width=2) if i == highlight else dict(width=0) for i in range(len(values))]
    fig = go.Figure(go.Bar(x=labels, y=values, marker=dict(color=colors, line=dict(color=[l["color"] if "color" in l else PANEL for l in lines], width=[l["width"] for l in lines])),
                           hovertemplate="%{x}: %{y:+.2f} pp<extra></extra>"))
    fig.add_hline(y=0, line_color=MUTED, line_width=1)
    fig.add_hrect(y0=-negligible, y1=negligible, fillcolor="rgba(154,169,187,0.08)", line_width=0)
    fig.update_yaxes(title=ylab, ticksuffix=" pp")
    fig.update_xaxes(tickfont=dict(family=MONO), tickangle=-45 if max(len(l) for l in labels) > 4 else 0)
    fig.update_layout(bargap=0.35)
    return _finish(fig, height)


def grouped_bars(categories: list[str], series: dict[str, list[float]], ylab: str, colors: list[str] | None = None, height: int = 380, suffix: str = "") -> go.Figure:
    fig = go.Figure()
    for (name, vals), color in zip(series.items(), colors or SERIES):
        fig.add_bar(name=name, x=categories, y=vals, marker_color=color, marker_line_width=0,
                    text=[f"{v:.2f}{suffix}" for v in vals], textposition="outside", cliponaxis=False, textfont=dict(family=MONO, color=INK, size=11),
                    hovertemplate=f"{name}<br>%{{x}}: %{{y:.3f}}{suffix}<extra></extra>")
    fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    fig.update_yaxes(title=ylab)
    return _finish(fig, height)


# ----------------------------------------------------------------------------- heatmaps
def score_heatmap(z, title: str | None = None, zmax: float = 1.0, height: int = 440) -> go.Figure:
    z = np.asarray(z)
    fig = go.Figure(go.Heatmap(z=z, x=[f"H{h}" for h in range(z.shape[1])], y=[f"L{l}" for l in range(z.shape[0])],
                               zmin=0, zmax=zmax, colorscale=SEQ, xgap=2, ygap=2, colorbar=_cbar("score"),
                               hovertemplate="layer %{y} · head %{x}<br>score %{z:.3f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed", title="layer", showgrid=False)
    fig.update_xaxes(title="head", showgrid=False)
    return _finish(fig, height, title)


def depth_heatmap(z: np.ndarray, tokens: list[str], ylab: str, colorscale, zmin=None, zmax=None, zmid=None, customdata=None,
                  hovertemplate: str = "%{y}<br>%{x}<br>%{z:.3f}<extra></extra>", height: int = 440, cbar: str = "") -> go.Figure:
    """Rows = depth (0 = embeddings, k = after block k-1), columns = token positions."""
    L1 = z.shape[0]
    fig = go.Figure(go.Heatmap(z=z, x=list(range(len(tokens))), y=list(range(L1)), colorscale=colorscale, zmin=zmin, zmax=zmax, zmid=zmid,
                               xgap=1, ygap=1, customdata=customdata, hovertemplate=hovertemplate, colorbar=_cbar(cbar)))
    _token_axis(fig, tokens, "x")
    fig.update_yaxes(tickmode="array", tickvals=list(range(L1)), ticktext=["emb"] + [f"L{k}" for k in range(L1 - 1)], title=ylab, showgrid=False)
    return _finish(fig, height)


def vector_strip(vec: np.ndarray, cols: int = 64) -> go.Figure:
    rows = int(np.ceil(len(vec) / cols))
    padded = np.full(rows * cols, np.nan)
    padded[:len(vec)] = vec
    lim = float(np.nanmax(np.abs(vec))) or 1.0
    fig = go.Figure(go.Heatmap(z=padded.reshape(rows, cols), colorscale=DIV, zmin=-lim, zmax=lim, xgap=1, ygap=1,
                               customdata=np.arange(rows * cols).reshape(rows, cols),
                               hovertemplate="dimension %{customdata}<br>value %{z:.3f}<extra></extra>", colorbar=_cbar("value")))
    fig.update_xaxes(showticklabels=False, showgrid=False)
    fig.update_yaxes(showticklabels=False, showgrid=False, autorange="reversed")
    return _finish(fig, 40 + 17 * rows)


def similarity_matrix(sim: np.ndarray, tokens: list[str], height: int = 440) -> go.Figure:
    T = len(tokens)
    fig = go.Figure(go.Heatmap(z=sim, x=list(range(T)), y=list(range(T)), zmin=-1, zmax=1, colorscale=DIV, xgap=1, ygap=1,
                               customdata=np.array([[f"{_label(tokens[i])} · {_label(tokens[j])}" for j in range(T)] for i in range(T)]),
                               hovertemplate="%{customdata}<br>cosine %{z:.3f}<extra></extra>", colorbar=_cbar("cosine")))
    _token_axis(fig, tokens, "x")
    _token_axis(fig, tokens, "y", reverse=True)
    return _finish(fig, height)


# ----------------------------------------------------------------------------- lines & scatter
def layer_lines(x: list[int], series: dict[str, tuple[list[float], list[float] | None]], chance: float | None, ylab: str,
                height: int = 430, yrange=(0, 1.02)) -> go.Figure:
    fig = go.Figure()
    for (name, (mean, std)), color in zip(series.items(), SERIES):
        err = dict(type="data", array=std, visible=True, thickness=1, width=3, color=color) if std is not None and any(std) else None
        fig.add_trace(go.Scatter(x=x, y=mean, mode="lines+markers", name=name, line=dict(color=color, width=2),
                                 marker=dict(size=7, color=color, line=dict(color=PANEL, width=2)), error_y=err,
                                 hovertemplate=f"{name}<br>point %{{x}}: %{{y:.3f}}<extra></extra>"))
    if chance is not None:
        fig.add_hline(y=chance, line_color=MUTED, line_width=1, line_dash="dot",
                      annotation_text=f"chance {chance:.2f}", annotation_font=dict(color=MUTED, family=MONO, size=10), annotation_position="bottom right")
    fig.update_xaxes(title="residual-stream point (0 = embeddings, k = after block k−1)", dtick=1)
    fig.update_yaxes(title=ylab, range=list(yrange))
    return _finish(fig, height)


def simple_line(x, y, xlab: str, ylab: str, vline: float | None = None, vtext: str = "", height: int = 340) -> go.Figure:
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", line=dict(color=CYAN, width=2), marker=dict(size=5, color=CYAN),
                               hovertemplate=f"{xlab} %{{x}}<br>{ylab} %{{y:.3f}}<extra></extra>"))
    if vline is not None:
        fig.add_vline(x=vline, line_color=MUTED, line_width=1, line_dash="dot", annotation_text=vtext, annotation_font=dict(color=MUTED, family=MONO, size=10))
    fig.update_xaxes(title=xlab)
    fig.update_yaxes(title=ylab)
    return _finish(fig, height)


def pca_scatter(traces: list[dict], height: int = 520) -> go.Figure:
    """Rebuild one depth of E002's PCA figure from its stored traces (category colours are fixed, as in the run)."""
    symbols = {"explicit": "circle", "implicit": "diamond", "neutral": "square"}
    fig = go.Figure()
    for t in traces:
        cat, cond = t["name"].split(" (")[0], t["name"].split(" (")[1].rstrip(")")
        fig.add_trace(go.Scatter(x=t["x"], y=t["y"], mode="markers", name=t["name"], text=t.get("text"),
                                 marker=dict(color=EMOTION.get(cat, MUTED), symbol=symbols.get(cond, "circle"), size=8, opacity=0.85, line=dict(width=1, color=PANEL)),
                                 hovertemplate="%{text}<br>PC1 %{x:.2f} · PC2 %{y:.2f}<extra>" + t["name"] + "</extra>"))
    fig.update_xaxes(title="PC1")
    fig.update_yaxes(title="PC2")
    fig.update_layout(legend=dict(orientation="v", y=1, x=1.02, xanchor="left"))
    return _finish(fig, height)
