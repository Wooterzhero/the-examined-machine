"""Entry point: `lab dashboard`  ->  python -m streamlit run dashboard/app.py  (127.0.0.1:8590)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Interpretability Lab", page_icon=":material/biotech:", layout="wide", initial_sidebar_state="expanded")

from dashboard import common, style  # noqa: E402
from dashboard.views import experiment, explorer, findings, home  # noqa: E402

style.inject()
common.PAGES.update({
    "Home": st.Page(home.render, title="Home", default=True),                      # the default page is served at "/"
    "Model Explorer": st.Page(explorer.render, title="Model Explorer", url_path="explore"),
    "Experiment Explorer": st.Page(experiment.render, title="Experiment Explorer", url_path="experiment"),
    "Findings": st.Page(findings.render, title="Findings", url_path="findings"),
})
nav = st.navigation(list(common.PAGES.values()), position="hidden")    # the sidebar draws its own links, in its own order
common.sidebar()
nav.run()
