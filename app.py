import os
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError
from assistant import Workshop

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡")
st.title("Tower Site Support Assistant")
st.caption("Minhal Haroon Qazi · Module 8 · Fictional training data")

@st.cache_resource
def load_workshop():
    settings = dict(os.environ)
    try:
        settings.update(st.secrets.to_dict())
    except StreamlitSecretNotFoundError:
        pass
    return Workshop(settings)

workshop = load_workshop()
with st.form("evidence"):
    question = st.text_area("Question", placeholder="What does A-17 mean on the NS-200?")
    site = st.selectbox("Site (optional)", ["", *sorted(workshop.sites)])
    panels = [key for key, value in workshop.artifacts.items() if value["category"] == "field_panel"]
    panel = st.selectbox("Field capture (optional)", ["", *panels])
    submit = st.form_submit_button("Find evidence", type="primary")
if submit:
    if not question.strip():
        st.info("Enter a question to begin.")
    else:
        result = workshop.answer(question, site, panel)
        st.write(result["answer"])
        if result["diagram"]:
            info, path = workshop.artifact(result["diagram"])
            st.image(str(path), caption=info["artifact_id"])
        with st.expander("Evidence and tool trace"):
            st.json({"citations": result["citations"], "trace": result["trace"]})
