# ML Research Reasoning Agent

A reasoning agent that answers hard, multi-hop questions across a library of
machine-learning papers and **cites the exact passages** it used — so it reasons
across sources without hallucinating.

Built for the Agents League Hackathon (Reasoning Agents track) on **Foundry IQ**,
the agentic-retrieval layer in Azure AI Search.

## What it does

Ask a question that spans several papers — for example, *"Which methods handle
imbalanced tabular data, and what are the trade-offs?"* — and the agent:

- breaks the question into focused sub-queries,
- searches the indexed papers and re-runs weak searches to improve relevance,
- synthesizes a single answer grounded in what it found, with citations back to
  the exact paper and page,
- and tells you plainly when the papers don't contain the answer, instead of
  inventing one.

## How it works

```
PDFs  ->  Azure AI Search index  ->  Foundry IQ knowledge base  ->  Cited answer
(papers)   (chunk + embed)          (plans subqueries, retrieves,    (grounded,
                                     reflects, synthesizes)           with [ref_id]s)
```

Paper PDFs are chunked and embedded into an Azure AI Search index. A Foundry IQ
**knowledge source** and **knowledge base** sit on top and handle agentic
retrieval. The chat UI shows both the cited answer and the agent's retrieval
steps, so you can see how it reasoned.

## Project structure

| File | Purpose |
|---|---|
| `fetch_papers.py` | Downloads a set of arXiv PDFs into `papers/`. |
| `build_index.py` | Creates the index, embeds the papers, and sets up the Foundry IQ knowledge source + knowledge base. |
| `app.py` | Streamlit chat interface (the demo). |
| `ask.py` | Command-line version of the same query. |

## Setup

### Azure resources
1. **Azure AI Search** — Basic tier or higher, in a [region that supports agentic retrieval](https://learn.microsoft.com/azure/search/search-region-support).
2. **Microsoft Foundry** project, with two model deployments:
   - an embedding model: `text-embedding-3-large`
   - an LLM: `gpt-5-mini` (or another [supported model](https://learn.microsoft.com/azure/search/agentic-retrieval-how-to-create-knowledge-base#supported-models); update `.env` if you change it).

### Access
- On the Search service: enable role-based access and create a system-assigned managed identity.
- Grant your user on the Search service: `Search Service Contributor`, `Search Index Data Contributor`, `Search Index Data Reader`.
- On the Foundry/OpenAI resource: grant the Search service's managed identity `Cognitive Services User`, and grant your user `Cognitive Services OpenAI User`.

### Local
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --pre -r requirements.txt
cp .env.example .env        # fill in SEARCH_ENDPOINT and AOAI_ENDPOINT
az login
```

## Run

```bash
python fetch_papers.py "tabular deep learning" 12   # or add your own PDFs to papers/
python build_index.py                                # index + embed + knowledge base setup
streamlit run app.py                                 # chat UI
# command-line alternative:
python ask.py "Which methods handle imbalanced tabular data, and what are the trade-offs?"
```

## Notes
- Uses `azure-search-documents==12.1.0b1`; agentic retrieval is currently in public preview.
- Keep the paper set small (10–15) for fast, inexpensive indexing.
- Configuration lives in `.env` (never committed). Use `.env.example` as the template.
