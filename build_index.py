"""
build_index.py — one-shot setup of the Foundry IQ pipeline.

Steps:
  1. Create the Azure AI Search index (schema matches Microsoft's agentic-retrieval sample).
  2. Read every PDF in ./papers, extract text per page, split into chunks.
  3. Embed each chunk with Azure OpenAI (text-embedding-3-large, 3072 dims).
  4. Push the chunks into the index.
  5. Create a knowledge source over the index.
  6. Create a knowledge base (Foundry IQ) with answer synthesis.

Run once after `az login` and after filling in .env:
    python build_index.py
"""
import os
import re
import glob
from dotenv import load_dotenv
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.search.documents import SearchIndexingBufferedSender
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchIndex, SearchField, VectorSearch, VectorSearchProfile,
    HnswAlgorithmConfiguration, AzureOpenAIVectorizer, AzureOpenAIVectorizerParameters,
    SemanticSearch, SemanticConfiguration, SemanticPrioritizedFields, SemanticField,
    SearchIndexKnowledgeSource, SearchIndexKnowledgeSourceParameters, SearchIndexFieldReference,
    KnowledgeBase, KnowledgeBaseAzureOpenAIModel, KnowledgeSourceReference,
)
from azure.search.documents.knowledgebases.models import KnowledgeRetrievalOutputMode
from openai import AzureOpenAI
from pypdf import PdfReader

load_dotenv(override=True)

SEARCH_ENDPOINT = os.environ["SEARCH_ENDPOINT"]
AOAI_ENDPOINT = os.environ["AOAI_ENDPOINT"]
EMB_DEPLOYMENT = os.environ.get("AOAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-large")
EMB_MODEL = os.environ.get("AOAI_EMBEDDING_MODEL", "text-embedding-3-large")
GPT_DEPLOYMENT = os.environ.get("AOAI_GPT_DEPLOYMENT", "gpt-5-mini")
GPT_MODEL = os.environ.get("AOAI_GPT_MODEL", "gpt-5-mini")
API_VERSION = os.environ.get("AOAI_API_VERSION", "2024-10-21")
INDEX_NAME = os.environ.get("INDEX_NAME", "research-papers")
KS_NAME = os.environ.get("KNOWLEDGE_SOURCE_NAME", "research-knowledge-source")
KB_NAME = os.environ.get("KNOWLEDGE_BASE_NAME", "research-knowledge-base")

PAPERS_DIR = os.path.join(os.path.dirname(__file__), "papers")
CHUNK_CHARS = 1200
CHUNK_OVERLAP = 150

credential = DefaultAzureCredential()


def create_index():
    index = SearchIndex(
        name=INDEX_NAME,
        fields=[
            SearchField(name="id", type="Edm.String", key=True, filterable=True, sortable=True, facetable=True),
            SearchField(name="page_chunk", type="Edm.String", filterable=False, sortable=False, facetable=False),
            SearchField(name="page_embedding_text_3_large", type="Collection(Edm.Single)", stored=False,
                        vector_search_dimensions=3072, vector_search_profile_name="hnsw_text_3_large"),
            SearchField(name="page_number", type="Edm.Int32", filterable=True, sortable=True, facetable=True),
            SearchField(name="source_paper", type="Edm.String", filterable=True, sortable=True, facetable=True),
        ],
        vector_search=VectorSearch(
            profiles=[VectorSearchProfile(name="hnsw_text_3_large", algorithm_configuration_name="alg",
                                          vectorizer_name="azure_openai_text_3_large")],
            algorithms=[HnswAlgorithmConfiguration(name="alg")],
            vectorizers=[AzureOpenAIVectorizer(
                vectorizer_name="azure_openai_text_3_large",
                parameters=AzureOpenAIVectorizerParameters(
                    resource_url=AOAI_ENDPOINT, deployment_name=EMB_DEPLOYMENT, model_name=EMB_MODEL),
            )],
        ),
        semantic_search=SemanticSearch(
            default_configuration_name="semantic_config",
            configurations=[SemanticConfiguration(
                name="semantic_config",
                prioritized_fields=SemanticPrioritizedFields(
                    content_fields=[SemanticField(field_name="page_chunk")]),
            )],
        ),
    )
    SearchIndexClient(endpoint=SEARCH_ENDPOINT, credential=credential).create_or_update_index(index)
    print(f"[1/6] Index '{INDEX_NAME}' created or updated.")


def chunk_text(text):
    text = re.sub(r"\s+", " ", text).strip()
    chunks, start = [], 0
    while start < len(text):
        end = start + CHUNK_CHARS
        chunks.append(text[start:end])
        start = end - CHUNK_OVERLAP
    return [c for c in chunks if c.strip()]


def safe_id(s):
    return re.sub(r"[^A-Za-z0-9_=-]", "_", s)


def read_papers():
    docs = []
    pdfs = sorted(glob.glob(os.path.join(PAPERS_DIR, "*.pdf")))
    if not pdfs:
        raise SystemExit(f"No PDFs in {PAPERS_DIR}. Run fetch_papers.py or drop PDFs there.")
    print(f"[2/6] Reading {len(pdfs)} PDF(s)...")
    for path in pdfs:
        paper = os.path.splitext(os.path.basename(path))[0]
        try:
            reader = PdfReader(path)
        except Exception as e:
            print(f"  skip {paper}: {e}")
            continue
        for page_num, page in enumerate(reader.pages, start=1):
            page_text = page.extract_text() or ""
            for ci, chunk in enumerate(chunk_text(page_text)):
                docs.append({
                    "id": safe_id(f"{paper}_{page_num}_{ci}"),
                    "page_chunk": chunk,
                    "page_number": page_num,
                    "source_paper": paper,
                })
    print(f"      Produced {len(docs)} chunks.")
    return docs


def embed_docs(docs):
    aoai = AzureOpenAI(
        azure_endpoint=AOAI_ENDPOINT,
        azure_ad_token_provider=get_bearer_token_provider(credential, "https://cognitiveservices.azure.com/.default"),
        api_version=API_VERSION,
    )
    print(f"[3/6] Embedding {len(docs)} chunks with {EMB_DEPLOYMENT}...")
    BATCH = 16
    for i in range(0, len(docs), BATCH):
        batch = docs[i:i + BATCH]
        resp = aoai.embeddings.create(model=EMB_DEPLOYMENT, input=[d["page_chunk"] for d in batch])
        for d, item in zip(batch, resp.data):
            d["page_embedding_text_3_large"] = item.embedding
        print(f"      {min(i + BATCH, len(docs))}/{len(docs)}")
    return docs


def upload(docs):
    with SearchIndexingBufferedSender(endpoint=SEARCH_ENDPOINT, index_name=INDEX_NAME, credential=credential) as sender:
        sender.upload_documents(documents=docs)
    print(f"[4/6] Uploaded {len(docs)} chunks to '{INDEX_NAME}'.")


def create_knowledge_source():
    ks = SearchIndexKnowledgeSource(
        name=KS_NAME,
        description="Research paper chunks for grounded Q&A",
        search_index_parameters=SearchIndexKnowledgeSourceParameters(
            search_index_name=INDEX_NAME,
            source_data_fields=[
                SearchIndexFieldReference(name="id"),
                SearchIndexFieldReference(name="page_number"),
                SearchIndexFieldReference(name="source_paper"),
                SearchIndexFieldReference(name="page_chunk"),
            ],
        ),
    )
    SearchIndexClient(endpoint=SEARCH_ENDPOINT, credential=credential).create_or_update_knowledge_source(knowledge_source=ks)
    print(f"[5/6] Knowledge source '{KS_NAME}' created or updated.")


def create_knowledge_base():
    aoai_params = AzureOpenAIVectorizerParameters(
        resource_url=AOAI_ENDPOINT, deployment_name=GPT_DEPLOYMENT, model_name=GPT_MODEL)
    kb = KnowledgeBase(
        name=KB_NAME,
        models=[KnowledgeBaseAzureOpenAIModel(azure_open_ai_parameters=aoai_params)],
        knowledge_sources=[KnowledgeSourceReference(name=KS_NAME)],
        output_mode=KnowledgeRetrievalOutputMode.ANSWER_SYNTHESIS,
        answer_instructions=(
            "You answer research questions using ONLY the retrieved paper excerpts. "
            "Reason across multiple papers when needed, compare approaches, and note trade-offs. "
            "Cite every claim with the provided [ref_id:N] markers. "
            "If the excerpts do not contain the answer, say so plainly rather than guessing."
        ),
    )
    SearchIndexClient(endpoint=SEARCH_ENDPOINT, credential=credential).create_or_update_knowledge_base(kb)
    print(f"[6/6] Knowledge base '{KB_NAME}' created or updated. Pipeline is ready.")


if __name__ == "__main__":
    create_index()
    documents = read_papers()
    documents = embed_docs(documents)
    upload(documents)
    create_knowledge_source()
    create_knowledge_base()
    print("\nAll done. Run:  streamlit run app.py")
