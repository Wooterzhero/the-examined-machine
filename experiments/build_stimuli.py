r"""Write data/stimuli/emotion_v1.jsonl (+ .sha256) from milab.stimuli.

The file is versioned and must not be edited after an experiment has used it;
create emotion_v2 instead. Run with:  lab run experiments\build_stimuli.py
"""

from __future__ import annotations

import collections
import sys

from milab import paths, stimuli


def main() -> int:
    items = stimuli.build_emotion_v1()
    out = paths.STIMULI_DIR / "emotion_v1.jsonl"
    digest = stimuli.write_jsonl(items, out)
    counts = collections.Counter((it["category"], it["condition"]) for it in items)
    print(f"wrote {len(items)} items -> {out}\nsha256 {digest}")
    for (cat, cond), n in sorted(counts.items()):
        print(f"  {cat:8s} {cond:9s} {n:4d}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
