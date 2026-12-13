# NITAverse

<div align="center">

<br/>

> **A production-inspired campus RAG assistant built with FastAPI, LangChain, ChromaDB, Google Gemini, and Streamlit**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-nitaverse.streamlit.app-38BDF8?style=for-the-badge&logo=streamlit&logoColor=white)](https://nitaverse.streamlit.app)

<br/>

</div>

---

## What is NITAverse?

Most college websites bury critical information inside thousands of scattered PDF circulars, nested department pages, and legacy query-string URLs.

When a student needs to check hostel admission rules, B.Tech curriculum details, or scholarship deadlines, they should not have to dig through dozens of PDFs and broken navigation menus. They ask a question in plain English. A retrieval pipeline searches verified institute records in milliseconds, grounds an LLM strictly on those excerpts, and returns a clear answer with source links.

NITAverse is my ground-up implementation of this exact pattern — an end-to-end Retrieval-Augmented Generation (RAG) system built for **NIT Agartala**. It covers the complete lifecycle from recursive web crawling and OCR-backed PDF extraction to vector indexing, resilient LLM serving, and a custom dark-themed chat interface.

---

## Architecture

```text
                      ┌──────────────────────────┐
   nita.ac.in    ───▶ │   Crawlers & Extractors   │  (scripts/)
   (HTML + PDFs)      │  URL discovery, cleaner,  │
                      │  pdfplumber + Tesseract   │
                      └────────────┬─────────────┘
                                   │  chunk_size=500, overlap=50
                                   ▼
                      ┌──────────────────────────┐
                      │  ChromaDB + MiniLM-L6-v2  │  (backend/vector_db/)
                      │   10,485 indexed chunks   │
                      └────────────┬─────────────┘
                                   │  similarity_search(k=8)
                                   ▼
   ┌───────────┐      ┌──────────────────────────┐      ┌──────────────────────────┐
   │ Streamlit │ ───▶ │     FastAPI Backend       │ ───▶ │   Google Gemini Chain    │
   │  UI :8501 │ ◀─── │   :8000 (/chat, /health)  │ ◀─── │  Multi-model fallback    │
   └───────────┘      └──────────────────────────┘      └──────────────────────────┘
```

**Automated ingestion. Local semantic search. Grounded answers with zero hallucinations.**

```mermaid
flowchart LR
    Portal([nita.ac.in Portal]) -->|crawl & download| Scripts["Data Pipeline<br/>(scripts/)"]
    Scripts -->|chunk & embed| Chroma[(ChromaDB<br/>all-MiniLM-L6-v2)]
    User([Student / User]) -->|ask question| UI["Streamlit UI :8501<br/>(frontend/app.py)"]
    UI -->|POST /chat + history| API["FastAPI :8000<br/>(backend/main.py)"]
    API -->|top-k=8 search| Chroma
    Chroma -->|context + sources| API
    API -->|LCEL prompt| Gemini["Gemini Flash<br/>(auto-fallback chain)"]
    Gemini -->|grounded answer| API
    API -->|response + URLs| UI
```

| Component | Port | Role |
|---|---|---|
| `scripts/` | — (offline / CLI) | Data ingestion pipeline — discovers 5,267+ URLs, downloads 4,288+ PDFs, runs `pdfplumber` + Tesseract OCR, strips navigation boilerplate, generates metadata JSON, and builds the ChromaDB index. |
| `backend/` | 8000 | FastAPI RAG service — serves `POST /chat`, `GET /health`, and `POST /feedback`, manages in-memory LRU caching, multi-turn history enrichment, source deduplication, multi-model Gemini fallback, and startup auto-indexing. |
| `frontend/` | 8501 | Streamlit web interface — dark glassmorphism UI with quick-topic starter chips, live backend health badge, response latency tracking, clickable source links, and `👍 / 👎` feedback buttons. |

**Why RAG instead of fine-tuning?**
University circulars, exam schedules, and fee notices change every semester. Fine-tuning bakes static facts into model weights and still hallucinates. RAG keeps knowledge decoupled in ChromaDB so new notices can be indexed in seconds without retraining anything.

**Why `all-MiniLM-L6-v2` + ChromaDB?**
`sentence-transformers/all-MiniLM-L6-v2` runs locally on CPU at zero API cost and generates 384-dimensional embeddings fast enough for 10,485 chunks on a student laptop. ChromaDB persists the index locally on disk (`backend/vector_db`) with no external database required during development.

> **Reliability Note (SOLVED):** Relying on a single Gemini model endpoint caused `503 UNAVAILABLE` and `429 RESOURCE_EXHAUSTED` failures during demand spikes, while LangChain's default `max_retries=6` ate 60+ seconds before failing. The backend now uses a 4-model fallback chain (`gemini-3.6-flash` → `gemini-3.5-flash-lite` → `gemini-3.7-flash` → `gemini-3.8-flash`) with `max_retries=1` and `timeout=20` for sub-second fail-over.

**Why separate FastAPI and Streamlit?**
Decoupling the RAG engine (`backend/main.py`) from the UI (`frontend/app.py`) keeps heavy PyTorch/ChromaDB initialization isolated in the API server, lets the frontend stay lightweight for Streamlit Community Cloud, and exposes a clean REST API (`/docs`) usable by any client.

---

## Features

| Feature | Description |
|---|---|
| Automated web & PDF crawling | BFS crawlers discover domain pages and PDF notice attachments while normalizing legacy ASPX faculty query URLs |
| Hybrid PDF + OCR extraction | Extracts digital text with `pdfplumber` and falls back to 300 DPI `pytesseract` OCR for scanned circulars |
| Boilerplate sanitization | Strips 50+ repetitive college header/footer/navigation lines so embeddings store clean signal |
| Structured notice metadata | Parses department abbreviations and document keywords from URLs into `pdf_metadata.json` (4,288 records) |
| Semantic chunking & vector DB | Splits unified documents with `RecursiveCharacterTextSplitter` (`chunk_size=500`, `chunk_overlap=50`) into 10,485 ChromaDB chunks |
| Multi-model Gemini fallback | Automatically fails over across `gemini-3.6-flash`, `3.5-flash-lite`, `3.7-flash`, and `3.8-flash` on quota or demand spikes |
| Multi-turn conversation memory | Passes recent chat history to `/chat` and enriches short follow-up queries for accurate retrieval |
| Query response caching | In-memory LRU cache (128 entries) on FastAPI plus `@st.cache_data` (1h TTL) in Streamlit for instant FAQ responses |
| Source deduplication & links | Merges `www.` / non-`www.` duplicates and formats local paths into clickable `nita.ac.in` links |
| Input guardrails | Rejects empty queries and enforces a 500-character limit across both frontend and backend |
| Feedback & analytics logging | `👍 Helpful` / `👎 Needs Work` buttons log ratings to `feedback.log` via `POST /feedback` |
| Startup auto-indexing | Automatically populates ChromaDB from `pdf_metadata.json` on boot if `vector_db/` is empty in cloud containers |
| Live health & latency badge | Sidebar pings `GET /health` (`🟢 Backend Ready` / `🔴 Backend Offline`) and displays per-query response latency |

---

## Tech Stack

| Layer | Technology | Why This Choice |
|---|---|---|
| Language | Python 3.11+ | Standard ecosystem for web scraping, NLP, and LLM orchestration |
| Backend API | FastAPI + Uvicorn | Async-ready REST API with automatic Pydantic validation and Swagger UI (`/docs`) |
| RAG Orchestration | LangChain (LCEL) | Clean composable chain (`prompt | llm | StrOutputParser`) and text splitters |
| LLM | Google Gemini Flash | Fast, low-latency generation with multi-model fallback resilience |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Free, fast local CPU embeddings with strong semantic retrieval quality |
| Vector Store | ChromaDB (local) / AstraDB (cloud option) | Zero-setup persistent local vector storage with optional cloud scaling |
| Frontend UI | Streamlit | Rapid interactive chat interface with custom dark glassmorphism CSS |
| Ingestion & Parsing | BeautifulSoup4, `aiohttp`, `pdfplumber`, `pytesseract` | Handles both HTML pages and digital/scanned institute PDFs |

---

## Project Structure

```text
NITAverse/
│
├── .streamlit/
│   └── config.toml                 # Dark theme configuration for Streamlit Cloud
│
├── backend/                        # FastAPI REST backend & RAG engine
│   ├── __init__.py
│   ├── main.py                     # API routes (/chat, /health, /feedback), caching & fallback
│   └── check_db.py                 # ChromaDB collection count & diagnostic check
│
├── frontend/                       # Streamlit user interface
│   ├── __init__.py
│   ├── app.py                      # Dark glassmorphism UI, quick topics, history & feedback
│   ├── processor2.py               # Optional AstraDB cloud vector store helper
│   └── logo/nita-logo.png          # Institutional branding asset
│
├── scripts/                        # Data collection, cleaning & indexing pipeline
│   ├── web_url_crawler.py          # BFS crawler for nita.ac.in domain pages
│   ├── web_pdf_link_crawler.py     # PDF notice link discovery crawler
│   ├── all_url_extractor.py        # Combined extractor with faculty URL normalization
│   ├── pdf_link_correcter.py       # Regex URL cleaner for legacy ASPX links
│   ├── pdf_downloader.py           # Async batch PDF downloader + OCR fallback
│   ├── file_cleaner_script.py      # Header/footer/navigation boilerplate stripper
│   ├── pdf_metadata_gen.py         # Notice title & keyword extractor
│   ├── pdf_metadata_1.py           # Deep path URL decoder & metadata generator
│   ├── validate_dataset.py         # Schema integrity & URL inventory test suite
│   ├── processor.py                # Unified loader, chunker & ChromaDB builder
│   └── processor2.py               # AstraDB JSON embedding pipeline
│
├── data/
│   ├── url_list/                   # Discovered & cleaned institute URL inventories
│   └── processed/pdfs/pdf_metadata.json  # 4,288 structured notice metadata records
│
├── assets/
│   ├── ui-home.jpg                 # Dark glassmorphism landing & quick topics UI
│   ├── ui-chat.jpg                 # Live grounded RAG response demo
│   └── validation-results.svg      # Dataset & vector store validation preview
│
├── Dockerfile                      # Containerized FastAPI backend setup
├── render.yaml                     # Render web service blueprint
├── requirements.txt                # Core Python dependencies
├── .env.example                    # Environment configuration template
├── LICENSE                         # MIT License
└── README.md
```

---

## Getting Started

### Prerequisites

- Python 3.10+
- Google Gemini API key (free from [Google AI Studio](https://aistudio.google.com/apikey))

### 1. Clone the repository

```bash
git clone https://github.com/ayushhh-here/NITAverse.git
cd NITAverse
```

### 2. Create a virtual environment & install dependencies

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your Gemini API key:

```bash
cp .env.example .env
```

| Variable | Default | Where | Purpose |
|---|---|---|---|
| `GOOGLE_API_KEY` | *(required)* | `.env` / Backend | Google Gemini API key for LLM generation |
| `BACKEND_URL` | `http://127.0.0.1:8000` | `.env` / Streamlit Secrets | FastAPI backend URL queried by `frontend/app.py` |
| `ALLOWED_ORIGINS` | `*` | Backend | Comma-separated CORS origins for production |
| `ASTRA_DB_API_ENDPOINT` / `ASTRA_DB_TOKEN` | *(optional)* | `.env` | Only needed if using `frontend/processor2.py` cloud mode |

---

## API Endpoints

| Method & Path | Auth | Description |
|---|---|---|
| `GET /` | Public | Service info and Swagger docs pointer |
| `GET /health` | Public | Vector store name and Gemini LLM readiness check (`llm_ready`) |
| `POST /chat` | Public | Accept `user_query` + optional `history`, run RAG + fallback chain, return `response` & deduplicated `sources` |
| `POST /feedback` | Public | Record `up` / `down` user rating for a query into `feedback.log` |

---

## Running the Project

Start the **FastAPI backend** and **Streamlit UI** in two terminals from the repository root:

```bash
# Terminal 1 — FastAPI RAG backend (auto-indexes from pdf_metadata.json if vector_db is empty)
uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — Streamlit chat interface
streamlit run frontend/app.py
```

Open **`http://localhost:8501`** in your browser to use the UI, or **`http://localhost:8000/docs`** for interactive Swagger API testing.

![NITAverse Home UI](assets/ui-home.jpg)

![NITAverse Live Chat Demo](assets/ui-chat.jpg)

Send a test query via `curl`:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"user_query": "Tell me about the Production Engineering department"}'
```

Check backend readiness:

```bash
curl http://127.0.0.1:8000/health
```

---

## Cloud Deployment

1. **Backend (`backend/main.py` on Hugging Face Spaces Docker or Render):**
   - Deploy using the included [`Dockerfile`](Dockerfile) or [`render.yaml`](render.yaml).
   - Set `GOOGLE_API_KEY` in environment variables (and optionally lock `ALLOWED_ORIGINS` to your Streamlit URL).
   - On first startup, `ensure_vector_store_populated()` automatically indexes `data/processed/pdfs/pdf_metadata.json` into ChromaDB.
2. **Frontend (`frontend/app.py` on Streamlit Community Cloud):**
   - Connect `ayushhh-here/NITAverse` at [share.streamlit.io](https://share.streamlit.io/) with main file `frontend/app.py`.
   - In **App Settings → Secrets**, add:
     ```toml
     BACKEND_URL = "https://your-deployed-backend-url"
     ```

---

## Running Validation

Verify the notice metadata schema (`4,288` records) and URL inventory counts:

```bash
python scripts/validate_dataset.py
```

Check local ChromaDB chunk count:

```bash
python backend/check_db.py
```

![NITAverse Dataset Validation](assets/validation-results.svg)

---

## What I Learned Building This

**Real-world data cleaning is 60% of a RAG project**
Scraping `nita.ac.in` surfaced legacy ASPX faculty links (`faculty.aspx?nEmpID=...`), dead relative PDF paths, and 50+ lines of repetitive site-wide footer navigation on every page. Writing regex URL normalizers and boilerplate strippers improved retrieval quality far more than tweaking LLM parameters.

**`DirectoryLoader` defaults and encoding traps**
LangChain's `DirectoryLoader` defaults to `UnstructuredFileLoader`, which fails without the heavy `unstructured` package. Switching explicitly to `TextLoader` with UTF-8/autodetect encoding made loading 508 scraped web pages fast and dependency-light.

**Retry-backoff storms in LLM fallback chains**
My initial fallback loop wrapped `ChatGoogleGenerativeAI` with default settings (`max_retries=6`). When one Gemini model hit a `503` spike, exponential backoff burned over 60 seconds before even trying the second model, causing frontend read timeouts. Setting `max_retries=1` and `timeout=20` per candidate made fail-over nearly instantaneous.

**Balancing strict grounding vs. over-refusal**
A prompt that is too strict causes the LLM to refuse answering even when relevant department chunks are retrieved; increasing retrieval depth (`k=8`) and instructing the model to summarize all relevant facts present in the context fixed false refusals while preserving out-of-scope guardrails.

**Designing for ephemeral cloud containers**
Since `backend/vector_db/` is gitignored to keep the repository lightweight, a freshly deployed container starts with an empty ChromaDB directory. Adding `ensure_vector_store_populated()` on startup using the tracked `pdf_metadata.json` makes cloud deployments self-bootstrapping.

---

## Known Limitations

- ~~Single Gemini model dependency failing on demand spikes~~ **[SOLVED]**: Wired a 4-model fallback chain with fast fail-over (`max_retries=1`, `timeout=20`).
- ~~Local source file paths shown as raw Windows paths in UI~~ **[SOLVED]**: Added URL formatting and `www.` deduplication in `frontend/app.py` and `backend/main.py`.
- ~~Follow-up questions losing context~~ **[SOLVED]**: Added multi-turn `history` forwarding and short-query retrieval enrichment.
- `RESPONSE_CACHE` is stored in-memory in FastAPI and `feedback.log` is written to local disk — restarting the server clears cached responses and resets local logs.
- No scheduled cron/webhook yet to automatically re-crawl `nita.ac.in` when new circulars are uploaded.
- Full scraped `.txt` webpage dumps are excluded from git; cloud auto-indexing seeds ChromaDB from the 4,288 notice records in `pdf_metadata.json`.

---

## Roadmap

- [x] Recursive web crawler & PDF notice discovery pipeline
- [x] Boilerplate sanitization, OCR fallback & metadata unification
- [x] ChromaDB vector indexing (`all-MiniLM-L6-v2`) & FastAPI RAG backend
- [x] Dark glassmorphism Streamlit UI with quick topics & clickable sources
- [x] Multi-turn conversation history, response caching & feedback logging
- [x] Multi-model Gemini fallback & startup vector auto-indexing
- [ ] Scheduled GitHub Action to crawl and index newly published `nita.ac.in` circulars
- [ ] Persistent Redis cache & PostgreSQL feedback analytics store
- [ ] Automated RAG evaluation suite (retrieval recall & faithfulness metrics)

---

## License

MIT — use it, fork it, break it, learn from it. See [LICENSE](LICENSE) for details.

---

<div align="center">

Built by [ayushhh-here](https://github.com/ayushhh-here) · 3rd year B.Tech · NIT Agartala

*cheers !!!*

</div>
