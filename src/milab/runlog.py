"""Run folders.

Every experiment creates one folder under LAB/runs/<timestamp>_<name>/ holding:

    config.json       the parameters the experiment was run with
    environment.json  versions, GPU, git commit, uv.lock hash (from sysinfo)
    metrics.json      numbers logged during the run
    *.html            interactive figures (Plotly)
    summary.json      final results + finish time

Runs are append-only: never edit a run folder after the fact. If something was
wrong, run again and reference the new folder.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from . import paths, sysinfo


class Run:
    def __init__(self, name: str, config: dict[str, Any], notes: str = ""):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.name = name
        self.dir: Path = paths.RUNS_DIR / f"{stamp}_{name}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.config = config
        self.metrics: dict[str, Any] = {}
        self._write("config.json", config)
        self._write("environment.json", sysinfo.collect())
        if notes:
            (self.dir / "notes.md").write_text(notes + "\n", encoding="utf-8")
        print(f"[run] {self.dir}")

    def _write(self, filename: str, obj: Any) -> None:
        (self.dir / filename).write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")

    def log(self, **values: Any) -> None:
        """Record numbers. Call as run.log(accuracy=0.93, loss=0.21)."""
        self.metrics.update(values)
        self._write("metrics.json", self.metrics)

    def save_json(self, name: str, obj: Any) -> Path:
        self._write(f"{name}.json", obj)
        return self.dir / f"{name}.json"

    def save_figure(self, fig: Any, name: str, embed_js: bool = False) -> Path:
        """Save a Plotly figure as a standalone HTML file.

        embed_js=False keeps files small (~tens of KB) by loading plotly.js from
        a CDN when opened; embed_js=True makes a ~4 MB file that works offline.
        """
        out = self.dir / f"{name}.html"
        fig.write_html(out, include_plotlyjs=(True if embed_js else "cdn"), full_html=True)
        return out

    def finish(self, summary: dict[str, Any] | None = None) -> None:
        self._write("summary.json", {
            "finished_at": datetime.now().isoformat(timespec="seconds"),
            **(summary or {}),
        })
