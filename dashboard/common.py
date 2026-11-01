"""Shared pieces for every page: sidebar chrome, the model loaded on demand, the GPU readout, explanations, source labels."""

from __future__ import annotations

import gc
import html
import subprocess

import streamlit as st

from dashboard import concepts

MODEL_KEY = "model_device"          # present in session_state only while a model is loaded
PAGES: dict[str, object] = {}       # filled by app.py: name -> st.Page, so views and the sidebar can link to each other


# ----------------------------------------------------------------------------- hardware
def gpu_memory() -> tuple[int, int] | None:
    """(used, total) MiB for the whole PC, from nvidia-smi; None if unavailable."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        used, total = out.stdout.strip().splitlines()[0].split(",")
        return int(used), int(total)
    except Exception:
        return None


def cuda_available() -> bool:
    import torch
    return torch.cuda.is_available()


# ----------------------------------------------------------------------------- model
@st.cache_resource(show_spinner="Loading GPT-2 small from the pinned snapshot…")
def _load(device: str):
    from milab import models, repro
    repro.set_seed(0)
    return models.load_gpt2(device=device)      # weight processing on, as in the notebook, E001 and E003


@st.cache_resource(show_spinner=False)
def _state() -> dict:
    """Process-wide model status, shared by every browser tab; a page reload does not forget a loaded model."""
    return {}


def model_ready() -> bool:
    return MODEL_KEY in _state()


def model_device() -> str:
    return _state().get(MODEL_KEY, "")


def get_model():
    """(model, pin) if loaded, else (None, None). Never loads by itself."""
    if not model_ready():
        return None, None
    return _load(model_device())


def load_model(device: str) -> None:
    _load(device)
    _state()[MODEL_KEY] = device


def unload_model() -> None:
    _load.clear()
    _state().pop(MODEL_KEY, None)
    for key in [k for k in st.session_state if k.startswith(("trace", "cmp", "sweep", "map_"))]:
        del st.session_state[key]
    gc.collect()
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def require_model(what: str):
    """Returns (model, pin), or (None, None) after drawing an intentional empty state."""
    model, pin = get_model()
    if model is None:
        with st.container(border=True):
            st.markdown("**Model not loaded.** " + what)
            st.caption("Use *Load model* in the sidebar. Loading takes a few seconds and about 1 GB of GPU memory; *Unload* returns it.")
    return model, pin


@st.cache_data(show_spinner=False)
def snapshot_config() -> dict | None:
    """GPT-2's config.json from the pinned local snapshot (no network; the model itself is not loaded)."""
    import json
    from pathlib import Path
    from milab import models
    pin = models.read_pins().get("gpt2")
    if not pin:
        return None
    try:
        from huggingface_hub import snapshot_download
        folder = snapshot_download(pin["repo_id"], revision=pin["revision"], allow_patterns=["config.json"], local_files_only=True)
        c = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    d, L, H, V, ctx = c["n_embd"], c["n_layer"], c["n_head"], c["vocab_size"], c["n_positions"]
    n_params = V * d + ctx * d + L * (12 * d * d + 13 * d) + 2 * d       # embeddings + blocks (weights and biases) + final LayerNorm
    return {"n_layers": L, "n_heads": H, "d_model": d, "d_head": d // H, "d_mlp": 4 * d, "n_ctx": ctx, "d_vocab": V, "n_params": n_params}


# ----------------------------------------------------------------------------- chrome
def sidebar() -> None:
    from milab import models
    pin = models.read_pins().get("gpt2", {})
    with st.sidebar:
        st.markdown(
            f'<div class="lab-brand"><div class="name">INTERPRETABILITY LAB</div>'
            f'<div class="sub">GPT-2 small · {pin.get("revision", "")[:7] or "not pinned"} · local</div></div>',
            unsafe_allow_html=True)
        for name, icon in (("Home", ":material/home:"), ("Model Explorer", ":material/account_tree:"),
                           ("Experiment Explorer", ":material/science:"), ("Findings", ":material/menu_book:")):
            if name in PAGES:
                st.page_link(PAGES[name], label=name, icon=icon)
        st.markdown('<p class="lab-label" style="margin-top:14px">Model</p>', unsafe_allow_html=True)
        if model_ready():
            dev = "GPU" if model_device() == "cuda" else "CPU"
            st.markdown(f'<span class="lab-chip sel">loaded · {dev}</span>', unsafe_allow_html=True)
            if st.button("Unload model", width="stretch", help="Frees the model's memory. Pages that need it will ask again."):
                unload_model()
                st.rerun()
        else:
            st.markdown('<span class="lab-chip">not loaded</span>', unsafe_allow_html=True)
            options = ["GPU", "CPU"] if cuda_available() else ["CPU"]
            device = st.radio("Run on", options, horizontal=True, label_visibility="collapsed")
            if st.button("Load model", type="primary", width="stretch"):
                load_model("cuda" if device == "GPU" else "cpu")
                st.rerun()
        g = gpu_memory()
        if g:
            used, total = g
            st.markdown('<p class="lab-label" style="margin-top:14px">GPU memory · whole PC</p>', unsafe_allow_html=True)
            st.progress(min(used / total, 1.0), text=f"{used:,} / {total:,} MiB")
        st.markdown('<p class="lab-source" style="margin-top:18px">127.0.0.1:8590 · nothing leaves this PC<br>stop: <b>lab dashboard stop</b></p>', unsafe_allow_html=True)


def explain(key: str, label: str = "What am I looking at?") -> None:
    """A short optional explanation; nothing is shown until the control is opened."""
    with st.expander(label):
        st.markdown(concepts.TEXT[key])


def explain_inline(key: str, label: str = "What am I looking at?") -> None:
    """Same text, as a compact popover that fits beside controls."""
    with st.popover(label):
        st.markdown(concepts.TEXT[key])


def source(kind: str, detail: str = "") -> None:
    """Every panel says where its numbers come from: live computation or a stored record."""
    names = {"live": "LIVE", "run": "STORED RUN", "notebook": "NOTEBOOK RECORD", "journal": "JOURNAL · VERBATIM", "config": "CONFIG FILES"}
    cls = "lab-source live" if kind == "live" else "lab-source"
    st.markdown(f'<p class="{cls}"><b>{names[kind]}</b>{" · " + html.escape(detail) if detail else ""}</p>', unsafe_allow_html=True)


def title(text: str, sub: str | None = None) -> None:
    st.markdown(f"## {text}")
    if sub:
        st.caption(sub)


def stage(number: str, text: str) -> None:
    st.markdown(f'<p class="lab-stage">{number} · {text.upper()}</p>', unsafe_allow_html=True)


def label(text: str) -> None:
    st.markdown(f'<p class="lab-label">{html.escape(text)}</p>', unsafe_allow_html=True)
