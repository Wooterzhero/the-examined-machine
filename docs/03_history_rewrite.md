# 03 — Git history rewrite (2026-10-30)

The local history was rewritten once, before the first push to GitHub, to remove the
Windows username, absolute personal paths and a business email address. This is the
one exception to the rule that run records are never edited.

## Commit hashes

| Original | Rewritten | Commit |
|---|---|---|
| `18bafcc0f2293b15f11058add2536945c5b716e1` | `3a5757988c189a515b3b8fd5aaa3058785ea06ee` | Phase 0 + Phase 1 scaffolding |
| `6a696ee3aec0ceb578dc2b66188299c6f01f70c9` | `8a6c30ec1ef553e12c830e4bb28fddb882a57ab2` | E002 emotion probe, docs, notebook |
| `9aed83f4bc8d335e9ce40768e28cc75f66517be0` | `b4ff81d51afdd76b407baf7dfa5468688cb90810` | Redact machine paths |

The original hashes above are kept on purpose, as the record of this change. They no
longer exist in this repository, and they appear nowhere else in it.

## What changed in the rewritten commits

- **Identity:** author and committer email became the GitHub noreply address. The name
  `Leo` is unchanged.
- **Paths in run records, `data/models.yaml` and `runs/index.html`:** became `<LAB_ROOT>`
  and `<LAB_DATA>`, as HTML-escaped forms in `.html` files.
- **Paths in `docs/00_setup_proposal.md`:** the username became `<you>`.
- **Recorded commit hashes**, updated from `18bafcc` to `3a57579`, in three places:
  - `runs/20261030_004136_E002_emotion_probe/environment.json`, field `git.commit` (full hash)
  - `journal/E002_emotion_probe.md`, header
  - `docs/MORNING_REPORT.md`, section 1

The other three run folders record `git.commit: null` because they ran before the first
commit. Those values are unchanged.

## What did not change

Metrics, results, figures, stimuli, code, `uv.lock`, commit messages, author and
committer dates with time zones, file modes and commit order. The Hugging Face model
revision and all SHA-256 values are also unchanged. Every difference between the
original and rewritten commits was confirmed to be one of the substitutions above.

Code at each rewritten commit is identical to the original, so the hash in the E002 run
record checks out the same code that produced that run.

## Side effects

- The message of `b4ff81d` was kept word for word, but that commit no longer touches run
  records: those edits now sit in the two earlier commits. Those commits therefore show
  placeholders before the code that writes them (`paths.redact`) exists. Nothing reads
  these fields back, so behaviour is unaffected.
- The text of `docs/MORNING_REPORT.md` in the three rewritten commits describes the state
  at that time. The current version is correct.

## Noticed during the audit (older than the rewrite, unchanged by it)

- The E000 run's `uv_lock_sha256` matches no committed `uv.lock`. It ran before the first
  commit, so that lock file was never recorded.
- `data/stimuli/emotion_v1.jsonl` has CRLF line endings, and its recorded SHA-256 is of
  the newline-normalized text. `milab.stimuli` verifies it correctly; a plain `sha256sum`
  of the file will not match.

## Backup

The original history is kept outside this repository, as a git bundle, at
`<LAB_DATA>\history-rewrite\pre-rewrite.bundle`. It still contains the removed personal
data, so it must never be pushed. `lab remove-data` deletes it.
