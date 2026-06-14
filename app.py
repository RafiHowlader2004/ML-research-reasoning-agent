"""
app.py — the demo. A chat UI over your Foundry IQ knowledge base.

Run after build_index.py:
    streamlit run app.py

Shows, for every question:
  - the synthesized, cited answer
  - the agent's retrieval activity (subqueries it planned) -> proves multi-step reasoning
  - the source passages it grounded on -> proves accuracy / no hallucination
"""
import os
import json
from dotenv import load_dotenv
import streamlit as st
from azure.identity import DefaultAzureCredential
from azure.search.documents.knowledgebases import KnowledgeBaseRetrievalClient
from azure.search.documents.knowledgebases.models import (
    KnowledgeBaseRetrievalRequest, KnowledgeBaseMessage, KnowledgeBaseMessageTextContent,
    SearchIndexKnowledgeSourceParams, KnowledgeRetrievalMediumReasoningEffort,
)

load_dotenv(override=True)
SEARCH_ENDPOINT = os.environ["SEARCH_ENDPOINT"]
KS_NAME = os.environ.get("KNOWLEDGE_SOURCE_NAME", "research-knowledge-source")
KB_NAME = os.environ.get("KNOWLEDGE_BASE_NAME", "research-knowledge-base")

SYSTEM = (
    "You are a research assistant that answers questions about a library of ML papers. "
    "Always ground answers in the retrieved excerpts and cite them."
)


@st.cache_resource
def get_client():
    return KnowledgeBaseRetrievalClient(
        endpoint=SEARCH_ENDPOINT, knowledge_base_name=KB_NAME, credential=DefaultAzureCredential())


def ask(client, messages):
    req = KnowledgeBaseRetrievalRequest(
        messages=[
            KnowledgeBaseMessage(role=m["role"], content=[KnowledgeBaseMessageTextContent(text=m["content"])])
            for m in messages if m["role"] != "system"
        ],
        knowledge_source_params=[SearchIndexKnowledgeSourceParams(
            knowledge_source_name=KS_NAME,
            include_references=True,
            include_reference_source_data=True,
            always_query_source=True,
        )],
        include_activity=True,
        retrieval_reasoning_effort=KnowledgeRetrievalMediumReasoningEffort(),
    )
    result = client.retrieve(retrieval_request=req)
    answer = "\n\n".join(c.text for r in result.response for c in r.content) or "No answer returned."
    activity = [a.as_dict() for a in result.activity] if result.activity else []
    references = [r.as_dict() for r in result.references] if result.references else []
    return answer, activity, references


st.set_page_config(page_title="ML Research Reasoning Agent", page_icon=":books:", layout="centered")
st.title("ML Research Reasoning Agent")
st.caption("Grounded, cited answers across a library of ML papers — powered by Foundry IQ agentic retrieval.")

if "messages" not in st.session_state:
    st.session_state.messages = [{"role": "system", "content": SYSTEM}]

for m in st.session_state.messages:
    if m["role"] == "system":
        continue
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if prompt := st.chat_input("Ask across the papers, e.g. 'Which methods handle imbalanced tabular data, and the trade-offs?'"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Planning subqueries, retrieving, and reasoning..."):
            client = get_client()
            answer, activity, references = ask(client, st.session_state.messages)
        st.markdown(answer)

        if activity:
            with st.expander("How the agent reasoned (retrieval activity)"):
                for a in activity:
                    atype = a.get("kind") or a.get("type") or a.get("activity_type") or "step"
                    search_args = a.get("search_index_arguments") or {}
                    subquery = search_args.get("search")
                    if subquery:
                        st.markdown(f"- **{atype}** — searched: `{subquery}`")
                    else:
                        st.markdown(f"- **{atype}**")

        if references:
            with st.expander(f"Sources ({len(references)} passages cited)"):
                for i, r in enumerate(references):
                    sd = r.get("source_data") or {}
                    paper = sd.get("source_paper", "unknown")
                    page = sd.get("page_number", "?")
                    snippet = (sd.get("page_chunk") or "")[:280]
                    st.markdown(f"**[{i}]** {paper}, p.{page}")
                    if snippet:
                        st.caption(snippet + "...")

    st.session_state.messages.append({"role": "assistant", "content": answer})
