from pathlib import Path

import streamlit as st

PAGE_ICON = str(Path(__file__).parent / "favicon.png")  # browser tab icon, same as the website

# Same links, same order, as PROFILE.links in theappendonly.github.io/projects.js. Change both together.
LINKS = [
    ("Substack", "https://theappendonly.substack.com"),
    ("GitHub", "https://github.com/theappendonly"),
    ("LinkedIn", "https://www.linkedin.com/in/daniel-v-johnston/"),
    ("Resume", "https://docs.google.com/document/d/1XaxrOQ7u2sODSdyvcqPkXeubHis1aZbSrdYN5KnG9g0/edit?usp=sharing"),
    ("Google Drive Resources", "https://drive.google.com/drive/folders/1SxMtp-iWkd3KtbO_tdab14lix20T2PEf?usp=drive_link"),
]
MODEL_POST = "https://theappendonly.substack.com/p/i-built-what-the-rating-agencies"


def sidebar_links():
    st.sidebar.markdown(f"[How the model works ↗]({MODEL_POST})")
    st.sidebar.markdown(" · ".join(f"[{label}]({url})" for label, url in LINKS))
