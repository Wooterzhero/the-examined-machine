# E002 — Emotional vs neutral sentences in GPT-2 small's residual stream

**Date:** 2026-10-30 · **Status:** planned · **Run folders:** (filled after run) · **Commit:** (filled after run)

## 1. Question
Do GPT-2 small's residual-stream activations linearly separate emotional from neutral sentences, and is that separation more than the presence of emotion words?

## 2. Hypothesis and prediction *(written before running)*
- **H1 (lexical):** Sentences with explicit emotion words are linearly separable from neutral ones at nearly every layer. *Prediction:* B (explicit vs neutral) > 0.90 balanced accuracy from the embedding layer onward.
- **H2 (beyond lexical):** Sentences conveying emotion through behaviour only are separable from neutral action sentences in middle layers. *Prediction:* A (implicit vs neutral) peaks at 0.70–0.90 somewhere in layers 4–9 and is lower at the embedding layer (0 point) than at its peak.
- **H3 (shared direction):** A probe trained on explicit sentences transfers to implicit ones above chance. *Prediction:* C (explicit→implicit) 0.55–0.75 in middle layers; if the explicit probe keys only on emotion words, C ≈ 0.50.
- **H4 (categories):** The four emotions are distinguishable within the implicit condition. *Prediction:* F (4-way, implicit) 0.35–0.60 in middle layers vs chance 0.25; explicit higher.
- **Controls:** D (shuffled labels) ≈ 0.50 ± 0.06 at every layer. E (token count only) ≈ 0.50 if the stimuli are length-matched.

## 3. What would count against it
- A ≈ chance at every layer → H2 rejected for this stimulus set.
- E (length only) as high as A → the "separation" is a length confound, not emotion.
- D systematically > 0.56 → leakage in the cross-validation (e.g. grouping bug); results invalid until fixed.
- C ≈ 0.50 while A and B are high → explicit and implicit emotion use different directions (or the explicit probe is lexical).

## 4. Method
`experiments/E002_emotion_probe.py` on `data/stimuli/emotion_v1.jsonl` (sha256 recorded in config). GPT-2 small loaded **without** TransformerLens weight processing (raw residual stream). Features: resid_pre L0 + resid_post L0–L11 (13 points), mean over content tokens (main) and last token (secondary). Probe: standardize → logistic regression (C=0.5, balanced class weights). CV: 5-fold StratifiedGroupKFold grouped by predicate, so no predicate appears in both train and test. Shuffled control permutes labels at the predicate level (3 seeds). Transfer uses disjoint neutral predicate halves for train/test.

**Known limitations, stated up front:** (1) explicit predicates use a stative "was/felt X" frame, so B also measures a syntactic cue; (2) implicit predicates describe actions with high arousal (slamming, sobbing, trembling) while neutral ones are calm chores: A may partly reflect arousal/intensity rather than "emotion"; (3) 10 subjects × 100 predicates is small; results are about this stimulus set, not language in general.

## 5. Observations *(filled after run)*

## 6. Interpretation *(filled after run)*

## 7. Next steps
- If A is above chance: causal follow-up (ablate/steer along the probe direction) in Phase 4; sparse-autoencoder features in Phase 3.
