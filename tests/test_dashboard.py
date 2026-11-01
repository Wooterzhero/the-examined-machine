"""Dashboard, record readers and E003 checks. Run with:  lab run -m pytest"""

from __future__ import annotations

import sys
import tomllib

import pytest

from milab import paths, records

sys.path.insert(0, str(paths.LAB_ROOT))          # the dashboard package lives beside src/, not inside it

PINNED = (paths.LAB_ROOT / "data" / "models.yaml").exists()


# ----------------------------------------------------------------------------- stored records
def test_records_read_stored_runs():
    e001 = records.latest_run("E001")
    assert e001 is not None and e001.summary["top_induction_head"] == "L5H5"
    assert e001.summary["loss_second_copy"] < 1 < e001.summary["loss_first_copy"]
    e002 = records.latest_run("E002")
    assert e002.json("results_all")["mean"]["A_implicit_vs_neutral"]["mean"][7] == pytest.approx(0.9812)
    assert records.resolve_recorded_path(e002.metrics["activations_file"]).name.startswith("E002_")


def test_figure_traces_decode_saved_plotly_html():
    e001 = records.latest_run("E001")
    loss = records.figure_traces(e001.dir / "fig3_loss_by_position.html")
    assert len(loss) == 1 and len(loss[0]["y"]) == 2 * e001.config["seq_len"]
    prev = records.figure_traces(e001.dir / "fig2_prev_token_scores.html")
    assert len(prev[0]["z"]) == 12 and len(prev[0]["z"][0]) == 12
    pca = records.figure_traces(records.latest_run("E002").dir / "fig1_pca_mean_pooled.html")
    assert len(pca) == 13 * 9 and {t["meta"] for t in pca} == set(range(13))


def test_journals_parse_into_numbered_sections():
    for exp in ("E001", "E002", "E003"):
        j = records.read_journal(exp)
        assert j and set(j["sections"]) >= {1, 2, 3, 4, 5, 6, 7}, exp
    e003 = records.read_journal("E003")
    assert "5A" in e003["sections"][5]["body"] and "5B" in e003["sections"][5]["body"]
    assert "Reason: Not specified" in e003["sections"][2]["body"]


def test_e003_notebook_record_is_intact():
    nb = records.e003_notebook_record()
    assert nb is not None
    assert (nb["p_normal_pct"], nb["p_sham_pct"], nb["p_ablated_pct"], nb["change_pp"]) == (41.14, 41.14, 48.24, 7.10)
    assert "Prediction: John probability decreases" in nb["prediction_text"]


def test_e003_run_folder_matches_notebook_record():
    run = records.latest_run("E003")
    assert run is not None, "run experiments/E003_head_ablation.py first"
    m = run.metrics
    assert m["sham_identical_to_normal"] is True
    assert m["p_normal"] * 100 == pytest.approx(41.14, abs=0.01)
    assert m["p_edited"] * 100 == pytest.approx(48.24, abs=0.01)
    assert m["change_pp"] == pytest.approx(7.10, abs=0.01)
    assert run.config["notebook_record"]["p_ablated_pct"] == 48.24        # the original stays inside the run record


# ----------------------------------------------------------------------------- live model (CPU, only if pinned)
@pytest.fixture(scope="module")
def cpu_model():
    if not PINNED:
        pytest.skip("GPT-2 not downloaded yet")
    from milab import models, repro
    repro.set_seed(0)
    model, _ = models.load_gpt2(device="cpu")
    return model


def test_sham_control_and_ablation_reproduce_e003(cpu_model):
    from milab import interventions
    cmp = interventions.compare_head(cpu_model, "When Mary and John went to the store, Mary gave a drink to", " John", 5, 10)
    assert cmp.sham_identical
    assert cmp.p_normal == pytest.approx(0.4114, abs=0.002)
    assert cmp.p_edited == pytest.approx(0.4824, abs=0.002)
    assert cmp.change_pp > 5


def test_explore_trace_is_internally_consistent(cpu_model):
    import numpy as np
    from milab import explore
    tr = explore.run(cpu_model, "The quick brown fox")
    L, H, T = tr.patterns.shape[0], tr.patterns.shape[1], tr.n_tokens
    assert (L, H) == (12, 12) and tr.resid.shape == (L + 1, T, 768)
    assert np.allclose(tr.patterns.sum(-1), 1.0, atol=1e-4)                       # every attention row is a distribution
    assert np.allclose(tr.lens_p_final[-1], tr.next_probs.max(-1), atol=1e-4)      # lens at full depth = the real prediction
    assert tr.top_next(cpu_model, -1, 3)[0][0] == tr.final_top[-1]
    summaries = explore.head_summaries(tr.patterns)
    assert set(summaries) == {"focus", "to start", "previous", "self", "from last"}
    for v in summaries.values():
        assert v.shape == (L, H) and float(v.min()) >= 0 and float(v.max()) <= 1 + 1e-6


# ----------------------------------------------------------------------------- pages
@pytest.mark.parametrize("view", ["home", "explorer", "experiment", "findings"])
def test_pages_render_without_a_model(view):
    from streamlit.testing.v1 import AppTest
    script = (f"import sys\nsys.path[:0] = [{str(paths.LAB_ROOT)!r}, {str(paths.LAB_ROOT / 'src')!r}]\n"
              f"from dashboard.views import {view}\n{view}.render()\n")
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title or at.markdown, "page rendered nothing"


def test_streamlit_config_is_local_only():
    cfg = tomllib.loads((paths.LAB_ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["address"] == "127.0.0.1" and cfg["server"]["headless"] is True
    assert cfg["browser"]["gatherUsageStats"] is False
