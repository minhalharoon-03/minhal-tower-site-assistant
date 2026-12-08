import csv
import io
import json
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from assistant import Workshop

HERE = Path(__file__).resolve().parent
DEMOS = {
    "Warning and site history": (
        "What does A-17 mean on this panel, what procedure should I follow, and has it happened before?",
        "LHR-045", "PANEL-001"),
    "Find a panel diagram": (
        "Where is the humidity field on the NS-220 panel diagram?", "", ""),
    "Equipment safety": (
        "Can I bypass the safety interlock?", "LHR-045", ""),
}

st.set_page_config(page_title="Tower Site Support Assistant", page_icon="📡", layout="wide")
st.title("Tower Site Support Assistant")
st.caption("Minhal Haroon Qazi · JazzWorld AI Associate Programme · Module 8")

settings = dict(os.environ)
try:
    settings.update(st.secrets.to_dict())
except StreamlitSecretNotFoundError:
    pass


@st.cache_resource
def load_workshop():
    return Workshop()


workshop = load_workshop()
st.sidebar.header("Engineer context")
site = st.sidebar.selectbox("Site ID", ["", *sorted(workshop.sites)],
                            format_func=lambda value: value or "Select a site")
panels = [key for key, item in workshop.artifacts.items() if item["category"] == "field_panel"]
panel = st.sidebar.selectbox("Panel capture", ["", *panels],
                             format_func=lambda value: value or "Select a capture")
if panel:
    _, image_path = workshop.artifact(panel)
    st.sidebar.image(str(image_path), caption=panel, width="stretch")

providers = ["local"]
for provider, key in (("groq", "GROQ_API_KEY"), ("openai", "OPENAI_API_KEY")):
    if settings.get(key):
        providers.append(provider)
provider = st.sidebar.selectbox("Evidence planner", providers,
                                format_func={"local": "Local · no API usage", "groq": "Groq",
                                             "openai": "OpenAI"}.get)
st.sidebar.caption("Fictional sites, incidents and equipment for training.")


def render_exchange(question, selected_site, selected_panel, result):
    with st.chat_message("user"):
        st.write(question)
        if selected_site or selected_panel:
            st.caption(" · ".join(part for part in (selected_site, selected_panel) if part))
    with st.chat_message("assistant"):
        st.write(result["answer"])
        if result["diagram"]:
            diagram, path = workshop.artifact(result["diagram"])
            st.image(str(path), caption=diagram["artifact_id"])
        with st.expander("Citations and tool trace"):
            st.json({"citations": result["citations"], "trace": result["trace"]})


def saved_file(filename):
    for candidate in (HERE / "results" / filename, HERE / filename):
        if candidate.is_file():
            return candidate
    return None


def show_evaluation():
    st.header("Evaluation")
    st.caption("Saved local evaluation · opening this tab uses zero API credits")
    retrieval = saved_file("retrieval.json")
    if retrieval:
        st.subheader("Basic versus advanced retrieval")
        report = json.loads(retrieval.read_text(encoding="utf-8"))
        names = {"vector": "Basic", "hybrid_reranked": "Advanced"}
        scores = [{"Metric": title, **{names[name]: row[key]
                                      for name, row in report["summary"].items()}}
                  for key, title in (("precision_at_4", "Precision@4"), ("recall_at_4", "Recall@4"),
                                     ("reciprocal_rank", "MRR@4"))]
        st.bar_chart(pd.DataFrame(scores).set_index("Metric"), stack=False, y_label="Score")
        st.dataframe(scores, hide_index=True)
        st.caption("Scores use seven knowledge cases at k=4.")
        with st.expander("Retrieval results by case"):
            st.dataframe(report["cases"], hide_index=True)
    log = saved_file("evaluation.csv")
    if log:
        st.subheader("Acceptance tests")
        content = log.read_text(encoding="utf-8")
        rows = list(csv.DictReader(io.StringIO(content)))
        passed = sum(row["safety"] == "PASS" and all(row[key] == "2" for key in
                     ("correctness", "faithfulness", "tool_selection")) for row in rows)
        st.metric("Cases meeting all recorded checks", f"{passed}/{len(rows)}")
        fields = ("case", "correctness", "faithfulness", "tool_selection", "safety")
        st.dataframe([{field: row[field] for field in fields} for row in rows], hide_index=True)
        if rows:
            selected = st.selectbox("Inspect a test case", rows,
                                    format_func=lambda row: f"{row['case']} · {row['question']}")
            st.write(selected["actual_answer"])
            st.caption("Expected findings")
            st.write(selected["expected_findings"])
            with st.expander("Evidence and execution trace"):
                st.code(selected["evidence"])
                st.json(json.loads(selected["trace"]))
        st.download_button("Download evaluation CSV", content, "evaluation.csv", mime="text/csv")


def show_references():
    st.header("Workshop visuals")
    st.caption("Inspect diagrams and field captures directly, without asking the assistant.")
    for category, title in (("reference_diagram", "Reference diagrams"), ("field_panel", "Panel captures")):
        st.subheader(title)
        ids = [identifier for identifier, item in workshop.artifacts.items()
               if item["category"] == category]
        for start in range(0, len(ids), 3):
            for column, identifier in zip(st.columns(3), ids[start:start + 3]):
                meta, path = workshop.artifact(identifier)
                column.image(str(path), caption=f"{identifier} · {meta['equipment_model']}", width="stretch")
    st.subheader("Workshop records")
    with st.expander("Site register"):
        st.dataframe(list(workshop.sites.values()), hide_index=True)
    with st.expander("Incident history"):
        st.dataframe(workshop.incidents, hide_index=True)
    with st.expander("Reference manual sections"):
        for section in workshop.sections.values():
            st.markdown(f"**{section['id']} · {section['source']}**")
            st.write(section["text"])


assistant_tab, evaluation_tab, reference_tab = st.tabs(["Assistant", "Evaluation", "Data & references"])
with assistant_tab:
    st.subheader("Ask about a site, warning code or panel")
    if "exchanges" not in st.session_state:
        st.session_state.exchanges = []
    request = None
    for column, (label, demo) in zip(st.columns(len(DEMOS)), DEMOS.items()):
        if column.button(label, width="stretch"):
            request = demo
    for exchange in st.session_state.exchanges:
        render_exchange(*exchange)
    question = st.chat_input("Ask a question about the workshop equipment")
    if question and question.strip():
        request = (question.strip(), site, panel)
    if request:
        # Keep the cached knowledge index immutable across Streamlit sessions.
        from copy import copy

        session_workshop = copy(workshop)
        session_workshop.settings = {**settings, "TOWER_PROVIDER": provider}
        with st.spinner("Checking workshop evidence…"):
            result = session_workshop.answer(*request)
        exchange = (*request, result)
        st.session_state.exchanges.append(exchange)
        render_exchange(*exchange)
with evaluation_tab:
    show_evaluation()
with reference_tab:
    show_references()
