"""Findings: the recorded experiments as research records. Charts are rebuilt from run folders; text is the journal, verbatim."""

from __future__ import annotations

import re
from pathlib import Path

import streamlit as st

from milab import records
from dashboard import charts, common

SECTIONS = {2: "Hypothesis and prediction", 3: "What would count against it", 4: "Method", 7: "Next steps"}


def _body(text: str) -> str:
    """Journal sub-headings (### 5A ...) become bold lines so they sit inside a column without dominating it."""
    return re.sub(r"^#{3,}\s+(.+)$", r"**\1**", text, flags=re.M)


def _header(j: dict, run: records.RunRecord | None) -> None:
    st.markdown(f"### {j['title']}")
    chips = [f'<span class="lab-chip sel">{j["status"] or "unknown"}</span>']
    if run:
        chips.append(f'<span class="lab-chip">{run.relative}</span>')
        chips.append(f'<span class="lab-chip">finished {run.summary.get("finished_at", "")[:16].replace("T", " ")}</span>')
    chips.append(f'<span class="lab-chip">{j["file"]}</span>')
    st.markdown(" ".join(chips), unsafe_allow_html=True)


def _question(j: dict) -> None:
    if 1 in j["sections"]:
        with st.container(border=True):
            common.label("Research question")
            st.markdown(j["sections"][1]["body"])


def _record(j: dict, run: records.RunRecord | None, extra_limits: list[str] | None = None) -> None:
    s = j["sections"]
    c1, c2 = st.columns(2, gap="large")
    with c1:
        common.label("Observations")
        common.source("journal")
        st.markdown(_body(s.get(5, {}).get("body", "_pending_")))
    with c2:
        common.label("Interpretation")
        common.source("journal")
        st.markdown(_body(s.get(6, {}).get("body", "_pending_")))
    common.explain("observation_vs_interpretation", "Why observations and interpretation are kept apart")
    for num in (2, 3, 4):
        with st.expander(SECTIONS[num]):
            st.markdown(s.get(num, {}).get("body", "_not recorded_"))
    lim = [p for p in s.get(4, {}).get("body", "").split("\n\n") if "limitation" in p.lower()]
    lim += [l for l in s.get(6, {}).get("body", "").splitlines() if "confidence" in l.lower() or "alternative explanation" in l.lower()]
    lim += extra_limits or []
    with st.expander("Limitations and confidence"):
        st.markdown("\n\n".join(lim) if lim else "_See Interpretation._")
    with st.expander("Reproducibility"):
        if run:
            env, pk = run.environment, run.environment.get("packages", {})
            git = env.get("git", {})
            rows = [
                f"- **Run folder:** `{run.relative}`",
                f"- **Code commit:** `{str(git.get('commit', ''))[:12]}`" + (" (working tree had uncommitted changes)" if git.get("dirty") else ""),
                f"- **Model:** GPT-2 small, revision `{str(run.summary.get('model_revision') or run.metrics.get('model_revision') or '')[:12]}`",
                f"- **Packages:** torch {pk.get('torch', '?')}, transformer-lens {pk.get('transformer-lens', '?')}, numpy {pk.get('numpy', '?')}, scikit-learn {pk.get('scikit-learn', '?')}",
                f"- **uv.lock:** `{str(env.get('uv_lock_sha256', ''))[:12]}`",
            ]
            if run.config.get("stimuli_sha256"):
                rows.append(f"- **Stimuli:** `{run.config['stimuli']}` sha256 `{run.config['stimuli_sha256'][:12]}…`")
            rows.append(f"- **Rerun:** `git checkout {str(git.get('commit', ''))[:7]}` · `lab setup` · `lab run experiments\\{run.name}.py`")
            st.markdown("\n".join(rows))
            common.explain("run_folder", "What a run folder holds")
            st.json(run.config, expanded=False)
        else:
            st.markdown("_No run folder._")
    with st.expander(SECTIONS[7]):
        st.markdown(s.get(7, {}).get("body", "_pending_"))


# ----------------------------------------------------------------------------- E001
def _e001(j: dict, run: records.RunRecord) -> None:
    _header(j, run)
    _question(j)
    common.source("run", run.relative)
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.plotly_chart(charts.score_heatmap(run.json("induction_scores"), "Induction score per head"), width="stretch", key="e001_ind")
        common.explain("induction", "Induction score")
    with c2:
        prev = records.figure_traces(run.dir / "fig2_prev_token_scores.html")
        if prev:
            st.plotly_chart(charts.score_heatmap(prev[0]["z"], "Previous-token score per head"), width="stretch", key="e001_prev")
            common.explain("prev_token", "Previous-token score")
    loss = records.figure_traces(run.dir / "fig3_loss_by_position.html")
    k1, k2, k3 = st.columns(3)
    k1.metric("Loss · first copy", f"{run.summary.get('loss_first_copy', float('nan')):.2f} nats")
    k2.metric("Loss · repeated copy", f"{run.summary.get('loss_second_copy', float('nan')):.2f} nats")
    k3.metric("Strongest induction head", run.summary.get("top_induction_head", "?"), f"score {run.summary.get('top_induction_score', 0):.3f}", delta_color="off")
    if loss:
        y = loss[0]["y"]
        S = run.config.get("seq_len", len(y) // 2)
        st.plotly_chart(charts.simple_line(list(range(len(y))), y, "position", "next-token loss (nats)", vline=S - 0.5, vtext="repeat starts"), width="stretch", key="e001_loss")
        common.explain("loss_curve", "The loss curve")
    _record(j, run)


# ----------------------------------------------------------------------------- E002
@st.cache_data(show_spinner=False)
def _pca_traces(run_dir: str) -> list[dict]:
    f = Path(run_dir) / "fig1_pca_mean_pooled.html"
    return records.figure_traces(f) if f.exists() else []


def _e002(j: dict, run: records.RunRecord) -> None:
    _header(j, run)
    _question(j)
    common.source("run", run.relative)
    results = run.json("results_all")
    pooling = st.radio("Features", ["mean", "last"], horizontal=True, format_func=lambda p: {"mean": "mean over the sentence's tokens", "last": "last token only"}[p])
    r = results[pooling]
    layers = list(range(len(r["A_implicit_vs_neutral"]["mean"])))
    names = {"A_implicit_vs_neutral": "A implicit vs neutral", "B_explicit_vs_neutral": "B explicit vs neutral",
             "C_transfer_explicit_to_implicit": "C transfer explicit→implicit", "D_shuffled_control_A": "D shuffled labels (control)",
             "E_length_only_A": "E token count only (baseline)"}
    common.label("Can a linear probe tell emotional from neutral sentences, at each depth?")
    st.plotly_chart(charts.layer_lines(layers, {lab: (r[k]["mean"], r[k]["std"]) for k, lab in names.items()}, 0.5, "balanced accuracy"), width="stretch", key="e002_bin")
    c = st.columns(3)
    with c[0]:
        common.explain_inline("probe", "Linear probe")
    with c[1]:
        common.explain_inline("balanced_accuracy", "Chance and controls")
    with c[2]:
        common.explain_inline("pooling", "Mean vs last token")
    common.label("Four emotions, within the implicit sentences")
    series4 = {"F implicit only": (r["F_4way_implicit"]["mean"], r["F_4way_implicit"]["std"]),
               "F explicit only": (r["F_4way_explicit"]["mean"], r["F_4way_explicit"]["std"]),
               "shuffled labels (control)": (r["F_4way_shuffled_implicit"]["mean"], r["F_4way_shuffled_implicit"]["std"])}
    st.plotly_chart(charts.layer_lines(layers, series4, 0.25, "balanced accuracy"), width="stretch", key="e002_4way")
    traces = _pca_traces(str(run.dir))
    if traces:
        common.label("PCA of the mean-pooled residual stream, one depth at a time")
        depth = st.slider("Depth (0 = embeddings, k = after block k−1)", 0, 12, 6, key="e002_pca_layer")
        st.plotly_chart(charts.pca_scatter([t for t in traces if t.get("meta") == depth]), width="stretch", key="e002_pca")
        common.explain("pca", "PCA")
    _record(j, run)


# ----------------------------------------------------------------------------- E003
def _e003(j: dict, run: records.RunRecord | None) -> None:
    _header(j, run)
    _question(j)
    nb = records.e003_notebook_record()
    st.markdown("**Two records, kept apart.** The measurement was made first in the exploration notebook, then reproduced by a script that saved a run folder. The original is never changed.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        with st.container(border=True):
            common.label("Original · notebook record")
            if nb:
                common.source("notebook", f"{nb['notebook']} · cell execution count {nb['execution_count']}")
                st.code(nb["prediction_text"] + "\n\n" + nb["output"], language="text", wrap_lines=True)
            else:
                st.markdown("_Notebook cell not found._")
    with c2:
        with st.container(border=True):
            common.label("Reproduction · stored run")
            if run:
                m = run.metrics
                common.source("run", run.relative)
                r1, r2 = st.columns(2)
                r1.metric("normal", f"{m['p_normal']:.2%}")
                r2.metric("silenced", f"{m['p_edited']:.2%}", f"{m['change_pp']:+.2f} pp")
                r3, r4 = st.columns(2)
                r3.metric("sham = normal", "yes" if m.get("sham_identical_to_normal") else "NO")
                r4.metric("matches notebook", "yes" if m.get("reproduces_notebook_within_0.01pp") else "NO", "within 0.01 pp", delta_color="off")
            else:
                st.markdown("_No finished run yet: `lab run experiments\\E003_head_ablation.py`._")
    common.explain("notebook_vs_run", "Notebook record vs reproduction")
    if run:
        m = run.metrics
        conds = ["normal", "sham control", "head silenced"]
        series, colors = {}, []
        if nb:
            series["notebook record (original)"] = [nb["p_normal_pct"], nb["p_sham_pct"], nb["p_ablated_pct"]]
            colors.append(charts.MUTED)
        series["this run (reproduction)"] = [m["p_normal"] * 100, m["p_sham"] * 100, m["p_edited"] * 100]
        colors.append(charts.CYAN)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            common.label("P(' John') in %, both records")
            st.plotly_chart(charts.grouped_bars(conds, series, "probability (%)", colors=colors, suffix="%"), width="stretch", key="e003_bars")
        with c2:
            sweep = m.get("extra_layer5_sweep_change_pp")
            if sweep:
                common.label("Extra measurement, not in the notebook: each layer-5 head silenced alone")
                st.plotly_chart(charts.delta_bars(sweep, [f"H{h}" for h in range(len(sweep))], run.config.get("head", 10), "change in P(' John')"), width="stretch", key="e003_sweep")
        if m.get("top10_normal") and m.get("top10_edited"):
            common.label("Top-10 next tokens, normal vs silenced")
            st.plotly_chart(charts.compare_prob_bars([tuple(x) for x in m["top10_normal"]], [tuple(x) for x in m["top10_edited"]], "normal", "L5H10 silenced", target=" John"), width="stretch", key="e003_top")
        common.explain("sham", "The sham control")
    _record(j, run, extra_limits=["One prompt, one head, zero-ablation only (see Interpretation for the alternatives that remain open)."])


def render() -> None:
    common.title("Findings", "Recorded experiments. Charts are rebuilt from the run folders; text is the journal, verbatim.")
    tabs = st.tabs(["E001 · Induction heads", "E002 · Emotion probe", "E003 · Head ablation"])
    for tab, exp, fn in zip(tabs, ["E001", "E002", "E003"], [_e001, _e002, _e003]):
        with tab:
            j = records.read_journal(exp)
            run = records.latest_run(exp)
            if not j:
                st.warning(f"No journal entry for {exp}.")
                continue
            if exp != "E003" and run is None:
                st.warning(f"No finished run folder for {exp}.")
                continue
            fn(j, run)
