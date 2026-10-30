# E002 — Emotional vs neutral sentences in GPT-2 small's residual stream

**Date:** 2026-10-30 · **Status:** done · **Run folders:** `runs/20261030_004136_E002_emotion_probe` · **Commit:** `3a57579` (code; see `environment.json`)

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

## 5. Observations
All numbers are balanced accuracy, mean over 5 predicate-grouped folds (± std across folds). Layer 0 = token embeddings (+ position), layer k = after block k−1. Figures: `fig1_pca_mean_pooled.html`, `fig2_probe_binary_{mean,last}.html`, `fig3_probe_4way_{mean,last}.html`; full table in `results_all.json`.

| analysis (mean-pooled) | layer 0 | peak (layer) | final (12) |
|---|---|---|---|
| A implicit vs neutral | 0.880 | **0.981 ± 0.038 (7)** | 0.964 |
| B explicit vs neutral | 0.993 | 1.000 (1–12) | 1.000 |
| C transfer explicit → implicit | 0.781 | 0.851 (12) | 0.851 |
| C transfer implicit → explicit | — | 0.953 (9) | — |
| D shuffled labels (3 seeds) | 0.482 | range 0.482–0.569 | 0.527 |
| E token count only | 0.568 (all layers; not activation-based) | | |
| F 4-way emotion, implicit | 0.522 | **0.755 ± 0.107 (9)** | 0.707 |
| F 4-way emotion, explicit | — | 0.960 ± 0.048 (7) | — |

- **Last-token features** tell a different story at layer 0: A = 0.554, B = 0.616, 4-way implicit = 0.20 (chance). They climb steadily: A = 0.89 by layer 3, 0.94 at 6, **0.98 at 9**; 4-way implicit reaches 0.76 at layer 8. Transfer explicit→implicit at the last token peaks at 0.90 (layer 4) and 0.90 (layer 12).
- **Length:** implicit predicates are slightly longer (12.0–12.9 tokens, by category) than neutral (11.95) and explicit (11.0–11.4). The length-only probe scores 0.568.
- **Shuffled control:** 12 of 13 layers ≤ 0.55; layer 10 reached 0.569 (3-seed mean), just above the pre-registered 0.56 line.
- **PCA (fig1):** at most layers the neutral sentences form a tight cluster; explicit sentences separate most clearly; implicit sentences spread between. Categories within the emotional group overlap heavily in PC1/PC2.
- Activations saved to `mi-lab-data\activations\E002_20261030_004136.npz` (1000 × 13 × 768, mean and last; ~80 MB).

## 6. Interpretation
- **H1 (lexical) — supported, trivially.** Explicit sentences are perfectly separable from the embedding layer on; the emotion word (and the "was/felt" frame) does all the work. B is a sanity check, not a finding.
- **H2 (beyond lexical) — only partly supported, and the pre-registered prediction was mis-framed.** A peaks at 0.98, far above the predicted 0.70–0.90, *but it is already 0.88 at the embedding layer*. A linear probe on mean-pooled token embeddings is essentially a bag-of-words classifier, so ~0.88 of the separation is vocabulary: the implicit-emotion predicates use verbs like *slammed, sobbed, trembled, grinning* while the neutral predicates are household chores (*printed, folded, watered*). The **stimulus set does not isolate "emotion" from "vocabulary of emotional behaviour"**, and a probe cannot tell those apart. The honest reading of A is: "these two sets of sentences are lexically and semantically different, and GPT-2's activations reflect that".
- **What the layer-wise pattern does show:** (i) mean-pooled accuracy rises 0.88 → 0.98, so contextual processing adds separability beyond the bag of embeddings; (ii) at the **last token** (always a period) nothing is decodable at layer 0 and nearly everything is by layer 7–9. That is a genuine observation about information *movement*: attention routes sentence-level information to the final position over the first ~7 layers. It is consistent with (but does not prove) a sentence-level summary forming there.
- **H3 (shared direction) — supported more strongly than predicted (0.75–0.85).** Alternative explanation we cannot rule out: the neutral class is a homogeneous "chores" cluster, so *any* probe of "not-chores vs chores" transfers across emotion conditions. The implicit→explicit direction transferring at 0.95 fits that alternative.
- **H4 (categories) — supported above prediction (0.76 vs 0.35–0.60), with the same caveat:** 0.52 of it is present at the embedding layer; the rise to 0.76 by layer 9 is the contextual part.
- **Controls:** D is within noise (one layer at 0.569; with 60 predicate groups the shuffled estimate has std ≈ 0.05, so no evidence of leakage). E = 0.568 means a *small* length confound exists; it is far below A, so length does not explain the result, but v2 stimuli should be length-matched.
- **Confidence:** high that the measurements are correct; **low** that they say anything specific about *emotion* rather than vocabulary/topic. This is the expected outcome of a first, deliberately simple probe, and it tells us exactly what to fix.

## 7. Next steps
1. **Stimuli v2 (highest priority):** neutral sentences with *high-arousal, non-emotional* action verbs (sprinted, hammered, hurled a ball), lexically matched to the implicit set; length-matched; several syntactic frames per class. Report every probe result as *delta over the layer-0 (bag-of-embeddings) probe*.
2. **Per-token analysis:** which tokens move the probe? Project the layer-7 probe direction onto each token's activation to see whether it is the verb alone or the whole clause.
3. **Causal test (Phase 4):** steer along the probe direction / ablate it and measure the effect on next-token predictions for emotion-relevant continuations. Probing shows *presence*; only interventions show *use*.
4. Phase 3: look for sparse-autoencoder features that respond to the implicit set (needs approval to download SAE weights).

## 7. Next steps
- If A is above chance: causal follow-up (ablate/steer along the probe direction) in Phase 4; sparse-autoencoder features in Phase 3.
