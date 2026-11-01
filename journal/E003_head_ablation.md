# E003 — Silence one attention head (L5H10) and watch the next-token prediction

**Date:** 2026-10-30 · **Status:** done · **Run folders:** `runs/20261030_234927_E003_head_ablation` · **Commit:** see `environment.json` (tree was dirty: dashboard work in progress)

**Provenance.** This experiment started as two cells in `notebooks/01_first_look_gpt2.ipynb` (a prediction cell, then the measurement cell, execution count 16). Section 5A below is the *original notebook result*, copied as recorded. Section 5B is a *new reproduction* by `experiments/E003_head_ablation.py`, which saves a run folder. The two are kept apart on purpose; the original is never overwritten.

## 1. Question
If one attention head in GPT-2 small, layer 5 head 10, is silenced for a single forward pass, does the model's probability for " John" after *"When Mary and John went to the store, Mary gave a drink to"* change by a practical amount?

## 2. Hypothesis and prediction *(written before running, verbatim from the notebook)*
```
E003 pre-run prediction
Prediction: John probability decreases
Reason: Not specified
Practical effect threshold: 5 percentage points
```

## 3. What would count against it
Only the threshold was stated in advance: a change smaller than 5 percentage points would mean no practical effect. No direction-of-failure was written down, so an *increase* was not anticipated either way. (Noted here as a lesson, not rewritten after the fact.)

## 4. Method
GPT-2 small at the pinned revision, loaded with `models.load_gpt2()` defaults (TransformerLens weight processing on, as in the notebook). Prompt as above; target token `" John"`. Three forward passes: **normal**; **sham control** (a hook on `blocks.5.attn.hook_z` that returns its input unchanged, which must reproduce the normal result exactly); **head silenced** (the same hook, with head 10's output set to zero at every position). Reported: P(" John") at the last position for each, and the change in percentage points. The script additionally silences each of the 12 heads of layer 5 one at a time, as an extra measurement that was *not* part of the original notebook cell.

## 5. Observations

### 5A. Original notebook result *(copied from the notebook, execution count 16)*
```
Normal:       41.14%
Sham control: 41.14%
Head disabled:48.24%
Change:       +7.10 percentage points
```

### 5B. Reproduction by the experiment script *(run folder above, CUDA)*
- P(" John"): **normal 0.411365 (41.14%) · sham 0.411365 (41.14%) · head silenced 0.482404 (48.24%)**; change **+7.10 percentage points**. The sham run reproduced the normal logits bit-for-bit. Both percentages match the notebook record to within 0.01 pp.
- Where the probability moved (top-10, normal → silenced): " John" 0.411 → 0.482; " them" 0.204 → 0.149; " the" 0.119 → 0.100; " Mary" 0.035 → 0.045; " their" 0.021 → 0.016; the rest changed by < 0.005.
- **Extra measurement, not in the original notebook:** silencing each layer-5 head alone changes P(" John") by: H0 +4.63, H1 −1.43, H2 −1.44, H3 −2.12, H4 +0.26, H5 +3.00, H6 −2.50, H7 −1.88, H8 +1.38, **H9 −10.12**, **H10 +7.10**, H11 −2.11 pp (`fig2_layer5_sweep.html`).

## 6. Interpretation
- **Reading:** the pre-registered prediction was wrong in direction and right about size: the effect is above the 5-point threshold, but P(" John") went *up*, not down. On this prompt, head L5H10's normal output pushes probability away from " John" and toward " them" (which lost 5.5 pp) and " the"; removing the head sharpens the name prediction. The reproduction is exact, so the original notebook number was not a fluke of that session.
- **Alternative explanations we cannot rule out:** (1) one prompt only, so this may be specific to this sentence rather than a property of the head; (2) zeroing a head's output is a strong, unnatural change the model never experienced in training, so part of the shift may be collateral damage rather than the head's "role" (mean-ablation would be the gentler test); (3) the change may be indirect, routed through later heads, rather than a direct push on the logits; (4) L5H10 is not among the heads the indirect-object-identification literature names (name movers in layers 9–10), so there is no prior reason to expect it to matter here.
- The extra sweep adds a lead: within layer 5 the head whose removal most *hurts* " John" is H9 (−10.1 pp), not H10. If a layer-5 head helps the name prediction on this prompt, it is H9.
- **Confidence:** high that the measurement is correct (sham identical, exact reproduction, pinned model); **low** that it says anything general about L5H10. A prediction with "Reason: Not specified" cannot be learned from when it fails; the next prediction should name the mechanism expected.

## 7. Next steps
- Repeat on more prompts of the same shape (swap the names, change the object) and report the mean change with its spread.
- Compare zero-ablation with mean-ablation of the same head.
- Test the heads the literature names for this task (L9H9, L9H6, L10H0 as name movers; L10H7, L11H10 as negative name movers) with a written mechanism prediction first.
- The dashboard's Experiment Explorer does each of these in one click; those results are exploratory until saved as a run folder.
