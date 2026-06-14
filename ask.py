"""
ask.py — no-frills command-line fallback for the demo.

    python ask.py "Which methods handle imbalanced tabular data, and the trade-offs?"

Use this if Streamlit gives you trouble while recording. Same knowledge base, same citations.
"""
import os
import sys
from dotenv import load_dotenv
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


def main(question: str):
    client = KnowledgeBaseRetrievalClient(
        endpoint=SEARCH_ENDPOINT, knowledge_base_name=KB_NAME, credential=DefaultAzureCredential())
    req = KnowledgeBaseRetrievalRequest(
        messages=[KnowledgeBaseMessage(role="user", content=[KnowledgeBaseMessageTextContent(text=question)])],
        knowledge_source_params=[SearchIndexKnowledgeSourceParams(
            knowledge_source_name=KS_NAME, include_references=True,
            include_reference_source_data=True, always_query_source=True)],
        include_activity=True,
        retrieval_reasoning_effort=KnowledgeRetrievalMediumReasoningEffort(),
    )
    result = client.retrieve(retrieval_request=req)
    answer = "\n\n".join(c.text for r in result.response for c in r.content)
    print("\n=== ANSWER ===\n")
    print(answer or "No answer returned.")
    if result.references:
        print("\n=== SOURCES ===")
        for i, r in enumerate(result.references):
            sd = (r.as_dict().get("source_data") or {})
            print(f"  [{i}] {sd.get('source_paper','?')}, p.{sd.get('page_number','?')}")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Summarize the main contribution across these papers."
    main(q)
