"""The Dark Technical design tokens and the few lines of CSS the theme file cannot express.

Streamlit's theme (see .streamlit/config.toml) carries colours, fonts and radii. This file
adds: monospaced measurement values, compact uppercase labels, the sidebar brand block and
the small inline chips used for tokens and source badges. Nothing here overrides layout.
"""

from __future__ import annotations

import streamlit as st

BG, SIDEBAR, PANEL, ELEVATED = "#0F141D", "#141B26", "#1B2532", "#243143"
INK, MUTED, BORDER = "#F0F3F8", "#9AA9BB", "#344153"
CYAN, TEAL = "#64C7D8", "#72D6BD"
MONO = "'Cascadia Mono', Consolas, ui-monospace, monospace"

CSS = f"""
<style>
[data-testid="stMetricValue"] {{ font-family: {MONO}; font-size: 1.55rem; letter-spacing: -0.01em; color: {INK}; }}
[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.74rem; letter-spacing: 0.06em; text-transform: uppercase; }}
[data-testid="stMetricDelta"] {{ font-family: {MONO}; font-size: 0.85rem; }}
h1, h2, h3 {{ letter-spacing: -0.015em; }}
h2 {{ font-weight: 600; }}
.lab-brand {{ padding: 2px 0 10px 0; border-bottom: 1px solid {BORDER}; margin-bottom: 8px; }}
.lab-brand .name {{ font-weight: 650; font-size: 0.95rem; color: {INK}; letter-spacing: 0.01em; }}
.lab-brand .sub {{ font-family: {MONO}; font-size: 0.72rem; color: {MUTED}; margin-top: 2px; }}
.lab-label {{ font-size: 0.72rem; letter-spacing: 0.07em; text-transform: uppercase; color: {MUTED}; margin: 0 0 4px 0; }}
.lab-chip {{ display: inline-block; margin: 2px 3px 2px 0; padding: 2px 7px; border-radius: 5px; border: 1px solid {BORDER};
             background: {PANEL}; font-family: {MONO}; font-size: 0.8rem; color: {INK}; }}
.lab-chip sup {{ color: {MUTED}; font-size: 0.6rem; margin-left: 3px; }}
.lab-chip.sel {{ border-color: {CYAN}; color: {CYAN}; }}
.lab-source {{ font-size: 0.74rem; color: {MUTED}; font-family: {MONO}; }}
.lab-source b {{ color: {TEAL}; font-weight: 600; }}
.lab-source.live b {{ color: {CYAN}; }}
.lab-stage {{ font-family: {MONO}; font-size: 0.72rem; color: {CYAN}; letter-spacing: 0.08em; }}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
