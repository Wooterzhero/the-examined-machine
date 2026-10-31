"""Model loading with pinned revisions.

"GPT-2 small" must mean the same bytes every time. The first download records
the exact Hub commit hash in data/models.yaml; every later load uses that hash
and works with Hugging Face in offline mode (the lab's default).
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import yaml

from . import paths

PINS_FILE = paths.LAB_ROOT / "data" / "models.yaml"

# "gpt2" is the Hub alias of openai-community/gpt2 and the name TransformerLens
# uses internally, so the cache folder name matches what the library looks for.
GPT2_REPO = "gpt2"
GPT2_FILES = [
    "config.json", "generation_config.json", "model.safetensors",
    "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
]


def read_pins() -> dict:
    if not PINS_FILE.exists():
        return {}
    return yaml.safe_load(PINS_FILE.read_text(encoding="utf-8")) or {}


def write_pins(pins: dict) -> None:
    PINS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PINS_FILE.write_text(yaml.safe_dump(pins, sort_keys=False), encoding="utf-8")


def download_gpt2() -> dict:
    """Fetch GPT-2 small (weights + tokenizer only) and pin its revision."""
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        raise RuntimeError("Downloads are blocked. Re-run with:  lab run experiments\\download_gpt2.py -Online")
    from huggingface_hub import HfApi, snapshot_download

    paths.assert_heavy_path(paths.HF_HOME)
    pins = read_pins()
    revision = pins.get("gpt2", {}).get("revision") or HfApi().model_info(GPT2_REPO).sha
    snapshot = snapshot_download(GPT2_REPO, revision=revision, allow_patterns=GPT2_FILES)
    size = sum(f.stat().st_size for f in Path(snapshot).rglob("*") if f.is_file())
    pins["gpt2"] = {
        "repo_id": GPT2_REPO,
        "canonical_repo": "openai-community/gpt2",
        "revision": revision,
        "files": GPT2_FILES,
        "snapshot_path": paths.redact(snapshot),
        "size_bytes": size,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_pins(pins)
    return pins["gpt2"]


def load_gpt2(device: str | None = None, processing: bool = True):
    """Return (HookedTransformer, pin).

    processing=True applies TransformerLens' standard weight processing
    (fold LayerNorm, center writing weights / unembed). Attention patterns are
    unaffected; the residual stream gets a constant per-position shift removed.
    Use processing=False when the raw residual stream itself is the object of
    study (E002).
    """
    import torch
    from transformer_lens import HookedTransformer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from huggingface_hub import snapshot_download

    pin = read_pins().get("gpt2")
    if not pin:
        raise RuntimeError("GPT-2 is not downloaded/pinned. Run:  lab run experiments\\download_gpt2.py -Online")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve the pinned snapshot folder from the local cache (works offline because the
    # revision is a full commit hash). Loading weights/tokenizer from that folder means no
    # by-name Hub lookups, including TransformerLens' internal tokenizer re-load.
    snapshot = snapshot_download(pin["repo_id"], revision=pin["revision"], allow_patterns=GPT2_FILES, local_files_only=True)
    hf_model = AutoModelForCausalLM.from_pretrained(snapshot)
    tokenizer = AutoTokenizer.from_pretrained(snapshot)
    model = HookedTransformer.from_pretrained(
        "gpt2",
        hf_model=hf_model,
        tokenizer=tokenizer,
        device=device,
        fold_ln=processing,
        center_writing_weights=processing,
        center_unembed=processing,
        revision=pin["revision"],   # forwarded to TransformerLens' internal AutoConfig("gpt2") call -> resolves offline by hash
    )
    model.eval()
    return model, pin
