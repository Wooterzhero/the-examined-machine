"""Fast checks that the lab's scaffolding behaves. Run with:  lab run -m pytest  (or: lab shell, then pytest)."""

from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import pytest

from milab import paths, runlog, stimuli, sysinfo


# ----------------------------------------------------------------------------- paths
def test_onedrive_guard_rejects_synced_paths(monkeypatch):
    monkeypatch.setenv("OneDrive", r"C:\Users\someone\OneDrive")
    assert paths.is_inside_onedrive(Path(r"C:\Users\someone\OneDrive\Desktop\LAB\x"))
    assert not paths.is_inside_onedrive(Path(r"C:\Users\someone\mi-lab-data\hf"))
    with pytest.raises(RuntimeError):
        paths.assert_heavy_path(Path(r"C:\Users\someone\OneDrive\big"))


def test_redact_hides_machine_paths():
    assert paths.redact(paths.LAB_DATA / "hf") == str(Path("<LAB_DATA>") / "hf")
    assert paths.redact(paths.LAB_ROOT / "runs") == str(Path("<LAB_ROOT>") / "runs")
    assert str(Path.home()) not in paths.redact(Path.home() / "x")


def test_data_dir_is_outside_onedrive():
    assert not paths.is_inside_onedrive(paths.LAB_DATA)


# ----------------------------------------------------------------------------- stimuli
def test_stimuli_are_balanced_and_deterministic():
    items = stimuli.build_emotion_v1()
    assert items == stimuli.build_emotion_v1()
    assert len(items) == len(stimuli.SUBJECTS) * sum(len(p) for p in stimuli.PREDICATES.values())
    by_group = collections.Counter(it["group"] for it in items)
    assert set(by_group.values()) == {len(stimuli.SUBJECTS)}            # every predicate with every subject
    by_subject = collections.Counter((it["subject"], it["category"]) for it in items)
    per_cat = collections.Counter(it["category"] for it in items)
    for (subj, cat), n in by_subject.items():
        assert n == per_cat[cat] // len(stimuli.SUBJECTS)                # subject carries no label information
    assert len({it["id"] for it in items}) == len(items)


def test_implicit_and_neutral_predicates_contain_no_emotion_words():
    offenders = []
    for (cat, cond), preds in stimuli.PREDICATES.items():
        if cond == "explicit":
            continue
        for p in preds:
            words = set(re.findall(r"[a-z\-]+", p.lower()))
            hit = words & stimuli.EMOTION_LEXICON
            if hit:
                offenders.append((cat, cond, p, hit))
    assert not offenders, offenders


def test_explicit_predicates_contain_an_emotion_word():
    for (cat, cond), preds in stimuli.PREDICATES.items():
        if cond != "explicit":
            continue
        for p in preds:
            assert set(re.findall(r"[a-z\-]+", p.lower())) & stimuli.EMOTION_LEXICON, p


def test_stimuli_file_roundtrip(tmp_path):
    items = stimuli.build_emotion_v1()
    digest = stimuli.write_jsonl(items, tmp_path / "s.jsonl")
    back, digest2 = stimuli.read_jsonl(tmp_path / "s.jsonl")
    assert back == items and digest == digest2
    assert (tmp_path / "s.sha256").read_text().strip() == digest


def test_committed_stimuli_match_source():
    """data/stimuli/emotion_v1.jsonl must equal what milab.stimuli builds (never hand-edited)."""
    f = paths.STIMULI_DIR / "emotion_v1.jsonl"
    if not f.exists():
        pytest.skip("stimuli not built yet")
    back, digest = stimuli.read_jsonl(f)
    assert back == stimuli.build_emotion_v1()
    assert f.with_suffix(".sha256").read_text().strip() == digest


# ----------------------------------------------------------------------------- run logging
def test_run_folder_records_config_and_environment(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    run = runlog.Run("T_unit", {"a": 1})
    run.log(x=2.0)
    run.finish({"ok": True})
    assert (run.dir / "config.json").exists()
    assert (run.dir / "environment.json").exists()
    assert (run.dir / "metrics.json").read_text().strip().startswith("{")
    assert "finished_at" in (run.dir / "summary.json").read_text()


def test_sysinfo_has_reproducibility_fields():
    info = sysinfo.collect()
    for key in ("python", "platform", "git", "uv_lock_sha256", "packages", "torch"):
        assert key in info


def test_sysinfo_contains_no_home_path():
    home = str(Path.home())
    assert home.lower() not in json.dumps(sysinfo.collect()).replace("\\\\", "\\").lower()


# ----------------------------------------------------------------------------- model (only if pinned)
@pytest.mark.skipif(not (paths.LAB_ROOT / "data" / "models.yaml").exists(), reason="GPT-2 not downloaded yet")
def test_gpt2_loads_offline_and_is_deterministic():
    import torch
    from milab import models
    model, pin = models.load_gpt2(device="cpu")
    assert model.cfg.n_layers == 12 and model.cfg.d_model == 768
    toks = model.to_tokens("The quick brown fox")
    with torch.no_grad():
        a = model(toks); b = model(toks)
    assert torch.equal(a, b)
    assert len(pin["revision"]) == 40
