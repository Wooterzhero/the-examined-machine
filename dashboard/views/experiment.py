"""Experiment Explorer: configure one edit to one attention head, run it beside a sham control, observe the effect."""

from __future__ import annotations

import streamlit as st

from milab import interventions
from dashboard import charts, common

PRESET = ("When Mary and John went to the store, Mary gave a drink to", " John", 5, 10)
NEGLIGIBLE_PP = 1.0        # below this the effect is reported as negligible


def _effect(change_pp: float) -> tuple[str, str]:
    if change_pp > NEGLIGIBLE_PP:
        return "increase", charts.POS
    if change_pp < -NEGLIGIBLE_PP:
        return "decrease", charts.NEG
    return "negligible", charts.NEUTRAL


def render() -> None:
    common.title("Experiment Explorer", "Change one thing inside the model for a single forward pass and watch the prediction. A sham control runs every time.")
    model, pin = common.require_model("Configure an edit below; running it needs the model.")

    # ---- 01 configure --------------------------------------------------------------------------------------------------
    common.stage("01", "Configure")
    with st.container(border=True):
        with st.form("intervention", border=False):
            prompt = st.text_input("Prompt", value=st.session_state.get("exp_prompt", PRESET[0]), max_chars=400)
            c1, c2, c3, c4 = st.columns([2, 1, 1, 2])
            target = c1.text_input("Target token (with its leading space)", value=st.session_state.get("exp_target", PRESET[1]), help="Must be a single GPT-2 token, e.g. ' John'.")
            layer = c2.number_input("Layer", 0, 11, int(st.session_state.get("exp_layer", PRESET[2])))
            head = c3.number_input("Head", 0, 11, int(st.session_state.get("exp_head", PRESET[3])))
            mode = c4.radio("Edit", ["Silence (set output to 0)", "Scale output"], index=0)
            scale = st.slider("Scale factor (only for 'Scale output')", 0.0, 2.0, 0.5, 0.1, help="1.0 changes nothing; 0 equals silencing; 2 doubles the head's output.")
            go = st.form_submit_button("Run normal · sham · edited", type="primary", disabled=model is None)
        st.caption("Default = the E003 setup. The edit lasts one forward pass; weights are never changed.")
    st.session_state.update(exp_prompt=prompt, exp_target=target, exp_layer=int(layer), exp_head=int(head))

    # ---- 02 run ------------------------------------------------------------------------------------------------------------
    common.stage("02", "Run")
    if go and model is not None:
        try:
            model.to_single_token(target)
        except Exception:
            st.error(f"`{target!r}` is not a single GPT-2 token. Add or remove the leading space, or pick a shorter word.")
            return
        with st.status("Running three forward passes…", expanded=True) as status:
            st.write("normal → sham control → edited")
            st.session_state["cmp"] = interventions.compare_head(model, prompt, target, int(layer), int(head),
                                                                 0.0 if mode.startswith("Silence") else float(scale), k=10)
            st.session_state.pop("sweep", None)
            status.update(label="Three forward passes done", state="complete", expanded=False)
    cmp = st.session_state.get("cmp")
    if cmp is None:
        st.markdown('<span class="lab-chip">no run yet</span>', unsafe_allow_html=True)
        st.caption("Press **Run** above. The sham control is a hook in the same place that returns its input unchanged; it must match the normal run exactly.")
        return
    what = "silenced" if cmp.scale == 0.0 else f"scaled ×{cmp.scale:g}"
    ok = cmp.sham_identical
    st.markdown(f'<span class="lab-chip sel">last run · L{cmp.layer}H{cmp.head} {what}</span> '
                f'<span class="lab-chip" style="border-color:{charts.POS if ok else charts.NEG}">sham {"identical to normal" if ok else "DIFFERS from normal"}</span>',
                unsafe_allow_html=True)
    if not ok:
        st.error("The sham run differs from the normal run. Treat this comparison as invalid until that is understood.")

    # ---- 03 observe ---------------------------------------------------------------------------------------------------------
    common.stage("03", "Observe")
    common.source("live", f"GPT-2 small {pin['revision'][:7]} on {common.model_device()} · hook {interventions.hook_name(cmp.layer)}")
    kind, color = _effect(cmp.change_pp)
    m1, m2, m3, m4 = st.columns([1, 1, 1, 1.4])
    m1.metric("P(target) · normal", f"{cmp.p_normal:.2%}")
    m2.metric("P(target) · sham", f"{cmp.p_sham:.2%}", "identical" if ok else "differs", delta_color="off" if ok else "inverse")
    m3.metric(f"P(target) · {what}", f"{cmp.p_edited:.2%}", f"{cmp.change_pp:+.2f} pp")
    with m4:
        st.markdown(f'<p class="lab-label">Effect on {cmp.target!r}</p><span class="lab-chip" style="border-color:{color};color:{color}">{kind}</span>'
                    f'<p class="lab-source" style="margin-top:6px">|change| ≥ {NEGLIGIBLE_PP:g} pp counts as an effect</p>', unsafe_allow_html=True)

    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        common.label("Top predictions · normal vs edited")
        st.plotly_chart(charts.compare_prob_bars(cmp.top_normal, cmp.top_edited, "normal", f"L{cmp.layer}H{cmp.head} {what}", target=cmp.target), width="stretch", key="cmp_bars")
    with c2:
        common.label("Where the probability moved")
        d_norm, d_edit = dict(cmp.top_normal), dict(cmp.top_edited)
        toks = sorted(set(d_norm) | set(d_edit), key=lambda t: -abs(d_edit.get(t, 0) - d_norm.get(t, 0)))[:8]
        deltas = [(d_edit.get(t, 0) - d_norm.get(t, 0)) * 100 for t in toks]
        st.plotly_chart(charts.delta_bars(deltas, [repr(t) for t in toks], toks.index(cmp.target) if cmp.target in toks else None, "change in probability", NEGLIGIBLE_PP), width="stretch", key="cmp_delta")

    with st.expander("What this result does and does not establish"):
        st.markdown(
            f"- **Does:** on *this prompt*, removing L{cmp.layer}H{cmp.head}'s output for one pass moved P({cmp.target!r}) by {cmp.change_pp:+.2f} points, "
            f"and the sham control shows the comparison machinery itself changes nothing.\n"
            f"- **Does not:** say what the head computes, whether the effect is direct or routed through later layers, or whether it holds on other prompts. "
            f"Zeroing a head is a strong, unnatural change; a large bar is a lead, not a mechanism.\n"
            f"- These numbers are live and unsaved. The recorded version of the default setup is **E003** on the Findings page."
        )
    common.explain("ablation", "Silencing a head")
    common.explain("sham", "The sham control")
    common.explain("percentage_points", "Percentage points")

    st.divider()
    common.label(f"Which head in layer {cmp.layer} matters most for {cmp.target!r} here?")
    if st.button(f"Silence each head of layer {cmp.layer} alone (12 passes)"):
        with st.status(f"{model.cfg.n_heads} forward passes…", expanded=False) as status:
            st.session_state["sweep"] = (cmp.layer, interventions.layer_sweep(model, cmp.prompt, cmp.target, cmp.layer, 0.0))
            status.update(label="Sweep done", state="complete")
    sweep = st.session_state.get("sweep")
    if sweep and sweep[0] == cmp.layer:
        vals = sweep[1]
        st.plotly_chart(charts.delta_bars(vals, [f"H{h}" for h in range(len(vals))], cmp.head, f"change in P({cmp.target!r})", NEGLIGIBLE_PP), width="stretch", key="sweep_bars")
        hi, lo = max(range(len(vals)), key=lambda h: vals[h]), min(range(len(vals)), key=lambda h: vals[h])
        st.caption(f"Largest increase H{hi} ({vals[hi]:+.2f} pp) · largest decrease H{lo} ({vals[lo]:+.2f} pp) · grey band = negligible. One prompt, one intervention type.")
        common.explain("sweep", "About the sweep")
