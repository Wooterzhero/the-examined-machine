r"""Write runs/index.html: one entry per run folder with links to its interactive figures.

Run with:  lab run experiments\build_index.py   (then open runs\index.html in a browser)
"""

from __future__ import annotations

import html
import json
import sys

from milab import paths

STYLE = """
body{font-family:system-ui,Segoe UI,sans-serif;max-width:980px;margin:2rem auto;padding:0 1rem;color:#1b1b1b;background:#fff}
h1{font-weight:600} .run{border:1px solid #ddd;border-radius:8px;padding:1rem 1.2rem;margin:1rem 0}
.run h2{margin:0 0 .3rem;font-size:1.05rem} .meta{color:#666;font-size:.85rem}
ul{margin:.5rem 0 0 1.1rem} code{background:#f3f3f3;padding:.1rem .3rem;border-radius:4px}
@media (prefers-color-scheme: dark){body{color:#e8e8e8;background:#141414}.run{border-color:#333}.meta{color:#999}code{background:#222}}
"""


def main() -> int:
    runs = sorted((p for p in paths.RUNS_DIR.iterdir() if p.is_dir()), reverse=True)
    parts = [f"<!doctype html><meta charset='utf-8'><title>MI Lab runs</title><style>{STYLE}</style>",
             "<h1>MI Lab · run index</h1><p class='meta'>Newest first. Figures open in a new tab. "
             "Each folder also holds <code>config.json</code>, <code>environment.json</code>, <code>metrics.json</code>.</p>"]
    for r in runs:
        summary = {}
        if (r / "summary.json").exists():
            try:
                summary = json.loads((r / "summary.json").read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass
        figs = sorted(r.glob("*.html"))
        parts.append(f"<div class='run'><h2>{html.escape(r.name)}</h2>"
                     f"<div class='meta'>finished {html.escape(str(summary.get('finished_at', '—')))}</div>")
        if figs:
            parts.append("<ul>" + "".join(f"<li><a href='{html.escape(r.name)}/{html.escape(f.name)}' target='_blank'>{html.escape(f.stem)}</a></li>"
                                          for f in figs) + "</ul>")
        keys = [k for k in summary if k not in ("finished_at",)][:6]
        if keys:
            parts.append("<ul>" + "".join(f"<li><code>{html.escape(k)}</code>: {html.escape(json.dumps(summary[k])[:160])}</li>"
                                          for k in keys) + "</ul>")
        parts.append("</div>")
    out = paths.RUNS_DIR / "index.html"
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out} ({len(runs)} runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
