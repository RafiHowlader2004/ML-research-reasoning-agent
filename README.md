# ML Research Reasoning Agent

A reasoning agent that answers hard, multi-hop questions across a library of ML
papers and **cites the exact passages** it used — so it reasons across sources
without hallucinating. Built for the Agents League Hackathon (Reasoning Agents
track) on **Foundry IQ** (agentic retrieval in Azure AI Search).

## How it works

```
PDFs  ->  Azure AI Search index  ->  Foundry IQ knowledge base  ->  Cited answer
(papers)   (chunk + embed)          (plans subqueries, retrieves,    (grounded,
                                     reflects, synthesizes)           with [ref_id]s)
```

You drop paper PDFs in `papers/`. `build_index.py` chunks and embeds them and
registers a Foundry IQ **knowledge source** + **knowledge base**. At query time
the knowledge base decomposes your question into subqueries, runs them, reruns
weak ones (the "agentic" loop, enabled by *medium* reasoning effort), and
synthesizes a cited answer. `app.py` is the chat UI; `ask.py` is a CLI fallback.

## Why this scores

| Rubric item | How this earns it |
|---|---|
| Accuracy & relevance (20%) | Every answer grounded in retrieved passages, with citations. |
| Reasoning & multi-step (20%) | The knowledge base plans subqueries and reflects — the UI shows this. |
| Reliability & safety (20%) | No hallucination by construction; says "not in the papers" when unsupported. |
| Microsoft IQ (required) | Core of the app *is* Foundry IQ agentic retrieval. |

---

## Setup runbook (budget ~2 hours; it's the only real blocker)

### 1. Azure resources
1. **Azure AI Search** service — **Basic tier or higher** (needed for semantic ranker + managed identity). Pick a [region that supports agentic retrieval](https://learn.microsoft.com/azure/search/search-region-support).
2. **Microsoft Foundry** project (creating it auto-creates the resource). In the Foundry portal, deploy two models:
   - an embedding model: `text-embedding-3-large`
   - an LLM: `gpt-5-mini` (if unavailable in your region, use another [supported model](https://learn.microsoft.com/azure/search/agentic-retrieval-how-to-create-knowledge-base#supported-models) and update `.env`).

### 2. Permissions (most common place to get stuck)
- On the **Search service**: enable role-based access, then create a **system-assigned managed identity**.
- Assign to **your own user** on the Search service: `Search Service Contributor`, `Search Index Data Contributor`, `Search Index Data Reader`.
- On the **Foundry/OpenAI resource**: assign `Cognitive Services User` to the **Search service's managed identity** (lets the index vectorize queries), and `Cognitive Services OpenAI User` to **your user** (lets `build_index.py` create embeddings).

> Short on time and roles are fighting you? Switch to key-based auth: use an admin API key for Search and an API key for Azure OpenAI, and swap `DefaultAzureCredential` accordingly. Keyless (below) is cleaner if it works.

### 3. Local setup
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install --pre -r requirements.txt
cp .env.example .env        # then fill in SEARCH_ENDPOINT and AOAI_ENDPOINT
az login                    # keyless auth via Microsoft Entra ID
```

---

## Run it

```bash
python fetch_papers.py "tabular deep learning" 12   # or drop your own PDFs in papers/
python build_index.py                                # one-shot: index + embed + Foundry IQ setup
streamlit run app.py                                 # the demo
# CLI fallback:
python ask.py "Which methods handle imbalanced tabular data, and what are the trade-offs?"
```

---

## Demo video script (~2.5 min)

1. **15s** — One line on the problem: answering across many papers without hallucinating.
2. **30s** — Show the pipeline diagram above; name Foundry IQ as the engine.
3. **60s** — Ask a hard multi-hop question in the app. Expand **"How the agent reasoned"** to show the subqueries it planned, and **"Sources"** to show the cited passages.
4. **30s** — Ask a follow-up to show multi-turn. Then ask something the papers *don't* cover, to show it declines instead of inventing.
5. **15s** — Close on the rubric fit (grounded, reasoned, reliable).

Pre-pick 3 questions that work well against *your* papers and rehearse once.

## Submission checklist
- [ ] Repo is **public** with this README.
- [ ] Demo video recorded and linked.
- [ ] **No confidential info** committed (`.env` is gitignored — keep it that way).
- [ ] Submit with buffer. Deadline is June 14 — don't aim for 11:59 PM.

## Notes
- Pinned to `azure-search-documents==12.1.0b1` (the beta containing the Foundry IQ / knowledge-base API). Agentic retrieval is in public preview.
- Keep the paper set small (10–15) for fast, cheap indexing during the sprint.
