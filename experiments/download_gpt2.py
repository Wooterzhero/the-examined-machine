r"""Phase 1 step 1: download GPT-2 small (124M) and pin its exact revision.

Only weights + tokenizer files are fetched (~0.55 GB), into the lab's
Hugging Face cache (mi-lab-data\\hf). Nothing else is downloaded.

Run with:  lab run experiments\download_gpt2.py -Online
"""

from __future__ import annotations

import json
import sys

from milab import models


def main() -> int:
    pin = models.download_gpt2()
    print(json.dumps(pin, indent=2))
    print(f"\nPinned {pin['repo_id']} @ {pin['revision']}  ({pin['size_bytes'] / 2**20:.0f} MiB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
