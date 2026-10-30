# E001 — Reproduce induction heads in GPT-2 small (calibration)

**Date:** 2026-10-30 · **Status:** done · **Run folders:** `runs/20261030_004028_E001_induction_heads` (an earlier folder, `…_003601_…`, failed at model load before the offline-loading fix and holds no results) · **Commit:** see `environment.json` / `git log`

## 1. Question
Do our tools (TransformerLens + our hooks/plots) recover a well-established result, the induction heads of GPT-2 small, before we use them on new questions?

## 2. Hypothesis and prediction *(written before running)*
- **H1:** GPT-2 small contains induction heads concentrated in layers 5–7 (Olsson et al. 2022; TransformerLens demos cite L5H1, L5H5, L6H9, L7H2, L7H10).
- **Predictions if H1 is true:**
  - On a repeated random-token sequence, mean next-token loss on the **second copy is far lower** than on the first (prediction: first ≈ 8–11 nats near uniform-over-vocab; second < 2 nats).
  - At least 3 heads have induction score > 0.5, all in layers 5–7; the cited heads score noticeably above the median head.
  - Previous-token heads (score > 0.5) appear in earlier layers (TransformerLens cites L4H11).

## 3. What would count against it
- No head above 0.5, or the top heads scattered across layers 0–3 and 9–11.
- No loss drop on the repeated copy (would mean the sequence construction or loss indexing is wrong).

## 4. Method
`experiments/E001_induction_heads.py`: batch 10 × 50 random tokens (ids 1000–20000), each sequence `[BOS, x, x]`. Induction score = mean attention from second-copy query positions to the token after the first occurrence (offset −(S−1) diagonal of the attention pattern). Previous-token score = offset −1 diagonal. Seed 0.

## 5. Observations
- Model: GPT-2 small, revision `607a30d7…`, 12 layers × 12 heads, loaded with TransformerLens default weight processing.
- Mean next-token loss: **first copy 12.37 nats, second copy 0.43 nats** (`fig3_loss_by_position.html` shows the drop at position 50).
- Induction score > 0.5: **L5H1 0.909, L5H5 0.936, L6H9 0.918, L7H2 0.840, L7H10 0.916**, and L10H1 0.538. Top head L5H5 (`fig1_induction_scores.html`).
- Previous-token score > 0.5: **L4H11 0.989**, L3H7 0.541 (`fig2_prev_token_scores.html`).
- `fig4_attention_L5_all_heads.html` (CircuitsVis) shows the layer-5 patterns on sequence 0: heads 1 and 5 form a clean off-diagonal stripe at offset −49.

## 6. Interpretation
- **Reading:** H1 supported. The five heads cited in the literature are exactly the five strongest heads in our measurement, with no tuning on our side; the previous-token head L4H11 also appears as expected. The loss drop (12.4 → 0.4 nats) shows the in-context copying behaviour those heads implement. Our pipeline (pinned offline model load → hooks → pattern indexing → plots) is validated.
- **Mismatch with predictions:** first-copy loss (12.4) was above the predicted 8–11 nats. Likely because the random tokens are drawn from ids 1000–20000 (mid-frequency sub-words) and placed in no syntactic order, so they are *less* likely than a uniform guess (ln 50257 = 10.8). Direction and magnitude of the drop are as predicted; the absolute first-copy value was a weak prediction, not a contradiction.
- **Not explained:** L10H1 (0.54) is a moderate induction-like head not in the cited list. Not investigated; noted for later.
- **Confidence:** high for the calibration purpose. Caveat: one seed, batch of 10 sequences of length 50; fine for a tool check, not a characterisation of all induction behaviour.

## 7. Next steps
- E002 emotion probe.
