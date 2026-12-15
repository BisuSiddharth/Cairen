# 🪨 Cairn

**Text in, trail markers out.** Cairn is a small toolkit of three AI text-intelligence tools that share one retrieval and LLM core. Every answer it gives points back to its sources, and when it isn't sure, it says so.

| Module | What it does |
|---|---|
| 📚 **Docs Assistant** | Ask questions over your internal PDFs and Markdown. Get cited answers, or an honest "I don't know" when confidence is low. |
| 🎯 **Gap Analyzer** | Compare a resume against a job description. Get a skill-alignment score, missing keywords, and tailored bullet rewrites. |
| 🚦 **Triage** | Classify support tickets and product reviews by sentiment, urgency, and the team that should handle them. |

---

## Table of Contents

1. [Why this exists](#why-this-exists)
2. [Architecture](#architecture)
3. [Module deep dives](#module-deep-dives)
4. [Tech stack](#tech-stack)
5. [Project structure](#project-structure)
6. [Getting started](#getting-started)
7. [API reference](#api-reference)
8. [Evaluation](#evaluation)
9. [Design decisions](#design-decisions)
10. [What I learned](#what-i-learned)
11. [Roadmap](#roadmap)

---

## Why this exists

Most "chat with your docs" demos fail in the same ways. They hallucinate when the answer isn't in the corpus, they give no way to verify a claim, and they are never measured. Cairn was built around three ideas:

1. **Grounding over fluency.** An answer without a source is a guess.
2. **Calibrated refusal.** Saying "I couldn't find that" is a feature.
3. **Measure everything.** Every module ships with a small evaluation set, so changes are judged by numbers instead of vibes.

The three modules look unrelated, but all of them follow the same loop: *turn text into a structured representation → compare or retrieve → explain the decision.* That shared loop is why they live in one codebase.

---

## Architecture

### High-level view

```mermaid
flowchart TB
    subgraph Clients
        UI[Streamlit UI]
        API[REST clients]
    end

    subgraph Gateway
        F[FastAPI app]
    end

    subgraph Modules
        D[Docs Assistant]
        G[Gap Analyzer]
        T[Triage]
    end

    subgraph Core["Shared Core"]
        P[Parsers<br/>PDF / MD / DOCX]
        E[Embedding service]
        L[LLM client<br/>structured output + retries]
        S[Schemas<br/>Pydantic]
    end

    subgraph Storage
        V[(Vector store<br/>Chroma)]
        B[(BM25 index)]
        M[(SQLite<br/>metadata + eval logs)]
    end

    UI --> F
    API --> F
    F --> D & G & T
    D --> P & E & L & V & B
    G --> P & E & L
    T --> E & L & M
    D --> M
```

### Docs Assistant pipeline (RAG)

```mermaid
flowchart LR
    subgraph Ingestion
        A[PDF / Markdown] --> B[Parse + clean]
        B --> C[Structure-aware chunking]
        C --> D[Embed]
        D --> E[(Vector store)]
        C --> F[(BM25 index)]
    end

    subgraph Query
        Q[Question] --> R[Query rewrite]
        R --> H[Hybrid retrieval<br/>dense + BM25]
        H --> RR[Rerank top-k]
        RR --> CG{Confidence<br/>gate}
        CG -->|high| GEN[Generate answer<br/>with citations]
        CG -->|low| FB[Fallback response]
        GEN --> V2[Citation verifier]
        V2 --> OUT[Answer + sources]
        FB --> OUT
    end

    E -.-> H
    F -.-> H
```

### Gap Analyzer pipeline

```mermaid
flowchart LR
    R[Resume] --> X1[Extract skills + experience]
    J[Job description] --> X2[Extract requirements]
    X1 --> N[Normalize skills<br/>taxonomy + aliases]
    X2 --> N
    N --> M[Match<br/>exact + semantic]
    M --> SC[Weighted score]
    M --> MK[Missing keywords]
    M --> BR[Bullet rewrites<br/>grounded in real experience]
    SC & MK & BR --> REP[Report]
```

### Triage pipeline

```mermaid
flowchart LR
    I[Ticket / review] --> PRE[Clean + language detect]
    PRE --> CL[LLM classifier<br/>JSON schema]
    CL --> RU[Rule layer<br/>keyword overrides]
    RU --> CAL[Confidence calibration]
    CAL -->|confident| RT[Route to team]
    CAL -->|uncertain| HR[Human review queue]
```

---

## Module deep dives

### 📚 Docs Assistant

**Ingestion**
- Parses PDFs (text layer, with OCR fallback for scanned pages) and Markdown.
- **Structure-aware chunking.** Markdown is split on headings first, then by token budget (about 400 tokens, 60-token overlap). Each chunk keeps its heading path (`Guide > Auth > Tokens`) as metadata and as a prefix in the embedded text.
- Every chunk stores `source_file`, `page`, `heading_path`, `chunk_id`, and a content hash, so re-ingesting an unchanged file does nothing.

**Retrieval**
- **Hybrid search:** dense vector similarity plus BM25, merged with Reciprocal Rank Fusion. Dense search handles paraphrase; BM25 handles exact identifiers, error codes, and acronyms.
- A cross-encoder **reranker** reorders the top 20 candidates down to the best 5.

**Confidence gate and fallback**
The gate decides whether the system answers at all. It combines three signals:

| Signal | Meaning |
|---|---|
| Top reranker score | Is there any strongly relevant chunk? |
| Score margin | Is the best chunk clearly better than the rest? |
| Answerability check | A cheap LLM call: "Can this question be answered *only* from this context?" |

If the combined score falls below the threshold, Cairn returns a fallback instead of a guess:

> *"I couldn't find a reliable answer in the indexed documents. The closest sections were: [1] `onboarding.md › Access`, [2] `security.pdf p.14`. Want me to search with different terms?"*

**Citations**
- The prompt numbers each context chunk, and the model must cite `[n]` inline.
- A **citation verifier** then checks that each cited chunk actually supports the sentence that cites it. Unsupported sentences are flagged or dropped.

---

### 🎯 Resume & JD Gap Analyzer

1. **Extraction.** An LLM with a strict JSON schema pulls structured data from each document (skills, tools, years of experience, seniority, domain terms).
2. **Normalization.** Aliases are collapsed against a small taxonomy (`k8s → Kubernetes`, `JS → JavaScript`, `postgres → PostgreSQL`).
3. **Matching.** Each JD requirement gets one of three statuses:
   - ✅ **Exact:** the skill is present.
   - 🟡 **Semantic:** a close equivalent exists (embedding similarity above a threshold), e.g. *GitHub Actions* against *CI/CD*.
   - ❌ **Missing:** nothing comparable was found.
4. **Scoring.** Requirements are weighted by importance (*must-have* = 3, *preferred* = 2, *nice-to-have* = 1). The score is `Σ(weight × match_strength) / Σ(weight)`, shown with a per-requirement breakdown so it can be explained.
5. **Bullet rewrites.** For each gap, Cairn suggests rewrites of *existing* resume bullets that use the JD's language and add measurable impact. It is **not allowed to invent experience.** If a gap has no honest bridge, it is reported as a learning gap instead of a rewrite.

---

### 🚦 Review & Ticket Triage

For each input, the classifier returns structured JSON:

```json
{
  "sentiment": "negative",
  "urgency": "high",
  "category": "billing",
  "route_to": "billing-support",
  "confidence": 0.91,
  "rationale": "Customer reports a duplicate charge and mentions a chargeback."
}
```

- **Sentiment:** positive / neutral / negative / mixed.
- **Urgency:** low / medium / high / critical.
- **Routing:** billing, technical, account/security, sales, product feedback, abuse/legal.
- **Rule layer:** deterministic overrides sit on top of the model, so phrases like "data breach", "legal action", or "can't log in to production" always escalate.
- **Human review queue:** anything below the confidence threshold is sent to a person, with the model's rationale attached.
- **Batch mode:** upload a CSV and get back a labeled CSV plus a summary dashboard.

---

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| Language | Python 3.11 | Best ecosystem for NLP and RAG |
| API | FastAPI + Pydantic | Typed schemas, automatic docs |
| Embeddings | `sentence-transformers` (BGE-small) | Free, local, good quality |
| Vector store | ChromaDB | Zero-ops, persistent, metadata filters |
| Keyword search | `rank_bm25` | Simple, exact-match strength |
| Reranker | Cross-encoder (`ms-marco-MiniLM`) | Large precision gain for low cost |
| LLM | Claude via the Anthropic API | Strong instruction following and JSON output |
| PDF parsing | `pymupdf` (+ Tesseract fallback) | Fast, keeps page numbers |
| UI | Streamlit | Quick to build, easy to demo |
| Storage | SQLite | Metadata, eval runs, review queue |
| Testing | pytest + a custom eval harness | Regression tests for quality, not just code |

---

## Project structure

```
cairn/
├── README.md
├── pyproject.toml
├── .env.example
├── cairn/
│   ├── api/
│   │   ├── main.py              # FastAPI app
│   │   └── routes/              # docs.py, gap.py, triage.py
│   ├── core/
│   │   ├── llm.py               # LLM client, retries, JSON validation
│   │   ├── embeddings.py
│   │   ├── parsers.py           # PDF / MD / DOCX → clean text
│   │   └── schemas.py           # Pydantic models
│   ├── docs_assistant/
│   │   ├── chunking.py
│   │   ├── indexer.py
│   │   ├── retriever.py         # hybrid + RRF + rerank
│   │   ├── confidence.py        # the gate
│   │   ├── generator.py
│   │   └── citations.py         # verifier
│   ├── gap_analyzer/
│   │   ├── extract.py
│   │   ├── taxonomy.json
│   │   ├── matcher.py
│   │   ├── scoring.py
│   │   └── rewrite.py
│   └── triage/
│       ├── classifier.py
│       ├── rules.py
│       └── queue.py
├── ui/
│   └── app.py                   # Streamlit front end
├── eval/
│   ├── datasets/                # qa_pairs.jsonl, gap_cases.jsonl, tickets.csv
│   ├── run_eval.py
│   └── reports/
└── tests/
```

---

## Getting started

```bash
# 1. Clone and install
git clone https://github.com/<you>/cairn.git
cd cairn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# 2. Configure
cp .env.example .env
# add ANTHROPIC_API_KEY=...

# 3. Index some documents
python -m cairn.docs_assistant.indexer --path ./my_docs

# 4. Run
uvicorn cairn.api.main:app --reload     # API on :8000
streamlit run ui/app.py                 # UI on :8501
```

**Key configuration** (`.env`):

| Variable | Default | Purpose |
|---|---|---|
| `CHUNK_TOKENS` | `400` | Target chunk size |
| `CHUNK_OVERLAP` | `60` | Overlap between chunks |
| `RETRIEVE_K` | `20` | Candidates before reranking |
| `RERANK_K` | `5` | Chunks passed to the LLM |
| `CONFIDENCE_THRESHOLD` | `0.55` | Below this, use the fallback |
| `TRIAGE_REVIEW_THRESHOLD` | `0.70` | Below this, send to a human |

---

## API reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/docs/ingest` | Upload and index PDFs or Markdown files |
| `POST` | `/docs/ask` | Ask a question and get an answer, citations, and a confidence score |
| `GET`  | `/docs/sources` | List indexed documents |
| `POST` | `/gap/analyze` | Resume + JD in, score, gaps, and rewrites out |
| `POST` | `/triage/classify` | Classify a single ticket or review |
| `POST` | `/triage/batch` | Classify a CSV |
| `GET`  | `/triage/review-queue` | Items waiting for a human decision |

Example:

```bash
curl -X POST localhost:8000/docs/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How do I rotate API keys?"}'
```

```json
{
  "answer": "Keys can be rotated from Settings → Security … [1][2]",
  "confidence": 0.82,
  "fallback": false,
  "citations": [
    {"id": 1, "source": "security.md", "heading": "API Keys > Rotation", "page": null},
    {"id": 2, "source": "runbook.pdf", "heading": null, "page": 7}
  ]
}
```

---

## Evaluation

Each module has a labeled dataset under `eval/datasets/` and is scored with `python eval/run_eval.py`.

| Module | Metrics |
|---|---|
| Docs Assistant | Retrieval **hit@5** and **MRR**; answer **faithfulness** (citation-verifier pass rate); **refusal accuracy** on unanswerable questions |
| Gap Analyzer | Skill-extraction **precision/recall**; rank correlation between Cairn's score and human-rated fit |
| Triage | **Macro-F1** for sentiment, urgency, and routing; **escalation recall** on critical tickets |

The unanswerable-question set (questions deliberately *not* covered by the docs) is the most important one. It is the only way to tell whether the confidence gate is working.

---

## Design decisions

| Decision | Alternative | Reason |
|---|---|---|
| Hybrid retrieval | Dense only | Dense search misses exact tokens like error codes and SKUs |
| Rerank after retrieval | Bigger `k` straight to the LLM | Cheaper, and less noise in the prompt |
| Heading-path prefix on chunks | Raw text chunks | Chunks make sense on their own; better recall |
| Verifier after generation | Trust the model's `[n]` | Models sometimes cite a source that doesn't support the claim |
| Rules layered over the LLM in triage | LLM only | Critical cases need deterministic guarantees |
| No fabricated resume content | "Just make it sound better" | Honesty matters, and invented experience gets people hurt in interviews |
| Shared `core/` | Three separate apps | One place to fix the LLM client, retries, and schemas |

---

## What I learned

> ✏️ *These are the lessons this architecture is designed around. Edit this section as you build, and replace anything that didn't match your experience with what actually happened. A learnings section is only worth reading if it's true.*

### Retrieval
- **Chunking matters more than the model.** Changing chunk strategy moved retrieval quality more than any model swap. Splitting on document structure beat splitting on a fixed character count.
- **Pure vector search has blind spots.** Exact strings (error codes, function names, product IDs) are exactly where embeddings are weakest. Adding BM25 fixed a whole class of misses.
- **A reranker is the best-value upgrade** in the pipeline: a small addition that noticeably sharpened the top results.

### Trust and honesty
- **Refusal is harder than answering.** Getting a model to say "not in the documents" reliably took a combination of retrieval scores, an answerability check, and strict prompting. No single one of them was enough.
- **Citations can lie.** A model can attach `[2]` to a sentence that source 2 doesn't support. Verifying citations after generation turned out to be necessary, not optional.
- **Confidence scores need calibration.** Raw model confidence is overconfident. Thresholds have to be tuned against labeled data, not picked by feel.

### Structured output
- **Schemas beat prompts.** Forcing JSON validated by Pydantic, with a retry-on-invalid loop, removed most parsing failures.
- **Rules and LLMs complement each other.** The LLM handles nuance; deterministic rules handle the cases where a miss is unacceptable.

### Product and engineering
- **Evaluation first, features second.** Building the eval set early made every later decision (chunk size, thresholds, prompts) a measurable experiment instead of an argument.
- **Explainability sells the score.** A match score alone feels arbitrary. The per-requirement breakdown made the Gap Analyzer feel trustworthy.
- **Scope the AI's authority.** The rewrite feature works because it's constrained to what the person has actually done.
- **A shared core pays off.** The second and third modules took a fraction of the time of the first because the LLM client, schemas, and embedding service already existed.

### Things I'd do differently
- Start with a tiny eval set on day one, even 20 examples.
- Log every query with its retrieved chunks from the beginning; debugging without that is guesswork.
- Pick one UI approach early and stop switching.

---

## Roadmap

- [ ] Streaming answers with live citation highlighting
- [ ] Multi-turn conversation with history-aware query rewriting
- [ ] Incremental re-indexing via file watchers
- [ ] Fine-tuned small model for triage (cheaper, faster, private)
- [ ] Multilingual support
- [ ] Feedback buttons (👍/👎) feeding back into the eval set
- [ ] Docker Compose deployment
- [ ] Slack and Zendesk integrations for triage

---

## License

MIT. See `LICENSE`.