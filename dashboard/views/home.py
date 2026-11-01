"""Home: the model, the experiment history, the tools, and the way into the Model Explorer."""

from __future__ import annotations

import json

import streamlit as st

from milab import models, paths, records
from dashboard import common, diagram

EXPERIMENTS = ["E000", "E001", "E002", "E003"]
TOOLS = [
    ("Model Explorer", "Tokens, a clickable map of all 144 attention heads, embeddings, the residual stream and the logit lens, measured live on your sentence."),
    ("Experiment Explorer", "Silence or scale one attention head for a single forward pass and compare predictions, always beside a sham control."),
    ("Findings", "E001–E003 as research records: question, hypothesis, method, observations, interpretation, limitations, reproducibility."),
]


def _jupyter_port() -> int | None:
    """Read-only: JupyterLab leaves one jpserver-<pid>.json per running server in DATA."""
    runtime = paths.LAB_DATA / "jupyter" / "runtime"
    for f in runtime.glob("jpserver-*.json") if runtime.exists() else []:
        try:
            return int(json.loads(f.read_text(encoding="utf-8")).get("port"))
        except Exception:
            continue
    return None


def render() -> None:
    common.title("Interpretability Lab", "A personal lab for looking inside GPT-2 small. Numbers here come from files on this PC or from the live model when you ask.")

    # ---- model --------------------------------------------------------------------------------------------------------
    pin = models.read_pins().get("gpt2")
    cfg = common.snapshot_config()
    left, right = st.columns([2.4, 1], gap="large")
    with left:
        common.label("GPT-2 small")
        if cfg:
            st.markdown(diagram.architecture_html(cfg), unsafe_allow_html=True)
            common.source("config", "data/models.yaml · snapshot config.json")
        else:
            st.warning("GPT-2 is not pinned or its snapshot is missing. Run `lab run experiments\\download_gpt2.py -Online` first.")
        common.explain("architecture", "How the pieces fit")
    with right:
        common.label("Status")
        if common.model_ready():
            st.markdown(f'<span class="lab-chip sel">model loaded · {"GPU" if common.model_device() == "cuda" else "CPU"}</span>', unsafe_allow_html=True)
        else:
            st.markdown('<span class="lab-chip">model not loaded</span>', unsafe_allow_html=True)
        jp = _jupyter_port()
        st.markdown(f'<span class="lab-chip">JupyterLab {"on port " + str(jp) if jp else "not detected"}</span>', unsafe_allow_html=True)
        g = common.gpu_memory()
        if g:
            st.metric("GPU · whole PC", f"{g[0]:,} MiB", f"of {g[1]:,}", delta_color="off")
        if pin:
            st.markdown(
                f'<p class="lab-source" style="margin-top:10px">revision <b>{pin["revision"][:12]}</b><br>'
                f'{pin.get("size_bytes", 0) / 1e6:,.0f} MB on disk · downloaded {str(pin.get("downloaded_at", ""))[:10]}<br>'
                f'offline · weights never leave mi-lab-data</p>', unsafe_allow_html=True)
        if "Model Explorer" in common.PAGES:
            st.page_link(common.PAGES["Model Explorer"], label="Open the Model Explorer", icon=":material/arrow_forward:")

    st.divider()

    # ---- experiment history ------------------------------------------------------------------------------------------
    common.label("Experiment history")
    for exp in EXPERIMENTS:
        j = records.read_journal(exp)
        run = records.latest_run(exp)
        c1, c2, c3, c4 = st.columns([0.6, 3, 0.9, 2.2])
        c1.markdown(f"`{exp}`")
        if j:
            title = j["title"].split("—", 1)[-1].strip() if "—" in j["title"] else j["title"]
            c2.markdown(title)
            c3.markdown(f'<span class="lab-chip">{j["status"] or "unknown"}</span>', unsafe_allow_html=True)
        else:
            c2.markdown("_no journal entry_")
        c4.markdown(f'<span class="lab-source">{run.relative if run else "no run folder"}</span>', unsafe_allow_html=True)
    st.caption("E000 is the GPU smoke test; E001 the tool check; E002 the first emotion probe; E003 the head ablation. Full records on the Findings page.")

    st.divider()

    # ---- tools --------------------------------------------------------------------------------------------------------
    common.label("Research tools")
    cols = st.columns(3, gap="medium")
    for col, (name, desc) in zip(cols, TOOLS):
        with col.container(border=True):
            st.markdown(f"**{name}**")
            st.caption(desc)
            if name in common.PAGES:
                st.page_link(common.PAGES[name], label="Open", icon=":material/arrow_forward:")
    st.caption("Load the model from the sidebar when you want live measurements; Findings and this page never need it. Every chart has a short optional explanation.")
