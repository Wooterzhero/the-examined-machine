"""Read-only access to what the lab has already produced.

Run folders, journal entries, the exploration notebook and the data embedded in
saved Plotly figures. Nothing here loads a model or writes a file. The dashboard
reads through this module so that every number it shows traces back to a file
in LAB (or to an activation dump in DATA that a run's metrics.json points to).
"""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import paths

JOURNAL_DIR = paths.LAB_ROOT / "journal"
NOTEBOOK = paths.LAB_ROOT / "notebooks" / "01_first_look_gpt2.ipynb"


# ----------------------------------------------------------------------------- runs
@dataclass
class RunRecord:
    dir: Path
    stamp: str
    name: str                     # e.g. "E001_induction_heads"
    config: dict[str, Any]
    environment: dict[str, Any]
    metrics: dict[str, Any]
    summary: dict[str, Any]

    @property
    def experiment(self) -> str:  # "E001"
        return self.name.split("_", 1)[0]

    @property
    def finished(self) -> bool:
        return bool(self.summary.get("finished_at"))

    @property
    def relative(self) -> str:
        return f"runs/{self.dir.name}"

    def json(self, name: str) -> Any:
        return _read_json(self.dir / f"{name}.json")

    def figures(self) -> list[Path]:
        return sorted(self.dir.glob("fig*.html"))


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def list_runs(runs_dir: Path | None = None) -> list[RunRecord]:
    """Every run folder, oldest first."""
    runs_dir = runs_dir or paths.RUNS_DIR
    out = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.exists() else []:
        m = re.match(r"(\d{8}_\d{6})_(.+)", d.name)
        if not m:
            continue
        out.append(RunRecord(d, m.group(1), m.group(2), _read_json(d / "config.json"), _read_json(d / "environment.json"),
                             _read_json(d / "metrics.json"), _read_json(d / "summary.json")))
    return out


def latest_run(experiment: str, finished_only: bool = True) -> RunRecord | None:
    runs = [r for r in list_runs() if r.experiment == experiment and (r.finished or not finished_only)]
    return runs[-1] if runs else None


def resolve_recorded_path(value: str) -> Path:
    """Turn a recorded '<LAB_DATA>\\...' or '<LAB_ROOT>\\...' location back into a real path."""
    text = value.replace("<LAB_DATA>", str(paths.LAB_DATA)).replace("<LAB_ROOT>", str(paths.LAB_ROOT)).replace("<HOME>", str(Path.home()))
    return Path(text)


# ----------------------------------------------------------------------------- journal
_SECTION = re.compile(r"^## (\d+)\.\s*(.+?)\s*$", re.M)


def read_journal(experiment: str) -> dict[str, Any] | None:
    """Parse journal/E###_*.md into its numbered sections (text is returned verbatim)."""
    files = sorted(JOURNAL_DIR.glob(f"{experiment}_*.md"))
    if not files:
        return None
    text = files[0].read_text(encoding="utf-8")
    lines = text.splitlines()
    title = lines[0].lstrip("#").strip() if lines else experiment
    header = next((l for l in lines[1:8] if l.startswith("**Date")), "")
    status = re.search(r"\*\*Status:\*\*\s*([A-Za-z]+)", header)
    sections: dict[int, dict[str, str]] = {}
    found = list(_SECTION.finditer(text))
    for i, m in enumerate(found):
        end = found[i + 1].start() if i + 1 < len(found) else len(text)
        body = text[m.end():end].strip()
        num = int(m.group(1))
        if num in sections:       # a journal may repeat a heading; keep both, in order
            sections[num]["body"] += "\n\n" + body
        else:
            sections[num] = {"title": m.group(2), "body": body}
    return {"experiment": experiment, "file": f"journal/{files[0].name}", "title": title, "header": header,
            "status": status.group(1).lower() if status else "", "sections": sections}


# ----------------------------------------------------------------------------- notebook
def notebook_cells(needle: str, notebook: Path = NOTEBOOK) -> list[dict[str, Any]]:
    """Cells of the exploration notebook whose source contains `needle`, with their text output."""
    if not notebook.exists():
        return []
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    out = []
    for c in cells:
        src = "".join(c.get("source", []))
        if needle not in src:
            continue
        text = "".join("".join(o.get("text", "")) for o in c.get("outputs", []) if o.get("output_type") == "stream")
        out.append({"cell_type": c["cell_type"], "execution_count": c.get("execution_count"), "source": src, "output": text})
    return out


def e003_notebook_record() -> dict[str, Any] | None:
    """The original E003 measurement as it stands in the notebook (prediction cell + ablation cell)."""
    pred = notebook_cells("E003 pre-run prediction")
    abl = [c for c in notebook_cells("ablate_head") if c["cell_type"] == "code"]
    if not pred or not abl:
        return None
    out = abl[0]["output"]
    vals = {k: float(v) for k, v in re.findall(r"(Normal|Sham control|Head disabled):\s*([\d.]+)%", out)}
    change = re.search(r"Change:\s*([+-]?[\d.]+) percentage points", out)
    if len(vals) < 3 or not change:
        return None
    return {
        "notebook": f"notebooks/{NOTEBOOK.name}",
        "prediction_text": pred[0]["source"].strip(),
        "execution_count": abl[0]["execution_count"],
        "source": abl[0]["source"].strip(),
        "output": out.strip(),
        "p_normal_pct": vals["Normal"], "p_sham_pct": vals["Sham control"], "p_ablated_pct": vals["Head disabled"],
        "change_pp": float(change.group(1)),
    }


# ----------------------------------------------------------------------------- saved figures
_DTYPES = {"f8": "<f8", "f4": "<f4", "i4": "<i4", "i2": "<i2", "i1": "<i1", "u1": "<u1", "u2": "<u2", "u4": "<u4", "i8": "<i8"}


def _decode(obj: Any) -> Any:
    """Plotly may store numeric arrays as base64 typed arrays; turn them back into lists."""
    if isinstance(obj, dict):
        if "bdata" in obj and "dtype" in obj:
            arr = np.frombuffer(base64.b64decode(obj["bdata"]), dtype=_DTYPES.get(obj["dtype"], obj["dtype"]))
            if "shape" in obj:
                arr = arr.reshape([int(s) for s in str(obj["shape"]).split(",")])
            return arr.tolist()
        return {k: _decode(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_decode(v) for v in obj]
    return obj


def figure_traces(path: Path) -> list[dict[str, Any]]:
    """The data traces stored inside a saved Plotly HTML figure (so charts can be rebuilt offline)."""
    text = Path(path).read_text(encoding="utf-8")
    start = text.find("Plotly.newPlot(")
    if start < 0:
        return []
    bracket = text.find("[", text.find(",", start))
    traces, _ = json.JSONDecoder().raw_decode(text, bracket)
    return _decode(traces)
