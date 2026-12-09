# NITAverse 🎓🤖

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/Orchestration-LangChain-1C3C3C.svg)](https://www.langchain.com/)
[![Gemini](https://img.shields.io/badge/LLM-Google%20Gemini%202.0%20Flash-4285F4.svg)](https://ai.google.dev/)
[![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-FC521F.svg)](https://www.trychroma.com/)

**NITAverse** is an intelligent, domain-specific Retrieval-Augmented Generation (RAG) virtual assistant designed for the students, faculty, and aspirants of the **National Institute of Technology, Agartala (NITA)**.

Instead of navigating through hundreds of scattered circulars, unstructured PDFs, and static web pages, **NITAverse** allows users to ask natural language questions and receive accurate, grounded answers backed by official institute notices.

---

## 🌟 Key Features

- **Automated Campus Web Crawler**: Discovers, scrapes, and parses official university URLs, faculty profiles, and departmental information.
- **Notice & PDF Ingestion Pipeline**: Scrapes circulars, admission notices, fee structures, and examination rules, parsing both digital text and tabular data.
- **Clean Vector Embeddings**: Uses high-performance local embeddings (`sentence-transformers/all-MiniLM-L6-v2`) and persistent vector storage with **ChromaDB**.
- **Context-Grounded LLM Responses**: Employs **Google Gemini** (`gemini-3.6-flash` with automatic multi-model fallback) via LangChain LCEL with strict grounding to eliminate hallucinations.
- **Multi-Turn Conversation Memory**: Enriches short follow-up questions with recent chat context for coherent multi-turn campus Q&A.
- **REST API Backend**: Scalable **FastAPI** service serving `/chat`, `/health`, and `/feedback` endpoints with input guardrails, LRU response caching, and startup vector auto-indexing.
- **Interactive Dark Glassmorphism UI**: Sleek **Streamlit** chat interface with NIT Agartala branding, quick-topic starter chips, clickable source citations, live backend health badge, and response latency metrics.

---

## 🏗️ System Architecture

```text
  [ NIT Agartala Portal (nita.ac.in) ]
                   │
                   ▼
  ┌─────────────────────────────────┐
  │  1. Data Ingestion & Crawling    │  ──> PDF Downloader & Link Correcter
  └─────────────────────────────────┘
                   │
                   ▼
  ┌─────────────────────────────────┐
  │  2. Text Extraction & Cleaning   │  ──> pdfplumber, regex cleaning, JSON schema
  └─────────────────────────────────┘
                   │
                   ▼
  ┌─────────────────────────────────┐
  │  3. Chunking & Vector Storage    │  ──> RecursiveCharacterTextSplitter
  │     (ChromaDB / all-MiniLM-L6)  │
  └─────────────────────────────────┘
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
┌──────────────┐      ┌─────────────────────────┐
│ User Query   │ ───> │ Similarity Search (Top-k)│
└──────────────┘      └─────────────────────────┘
                               │
                               ▼
                      ┌─────────────────────────┐
                      │ Context-Injected Prompt │
                      └─────────────────────────┘
                               │
                               ▼
                      ┌─────────────────────────┐
                      │ Google Gemini 2.0 Flash │
                      └─────────────────────────┘
                               │
                               ▼
                      ┌─────────────────────────┐
                      │ Streamlit Chat UI / API │
                      └─────────────────────────┘
```

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.10+ | Core development |
| **LLM** | Google Gemini 2.0 Flash | Natural language generation & reasoning |
| **Orchestration** | LangChain / LCEL | RAG pipelines, prompt templates, chains |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Dense semantic vector representations |
| **Vector DB** | ChromaDB / AstraDB | Persistent similarity vector search |
| **Backend** | FastAPI + Uvicorn | Asynchronous REST API service |
| **Frontend** | Streamlit | Chat user interface with custom NITA styling |
| **Data Ingestion**| BeautifulSoup4, pdfplumber, pypdf | Web scraping and PDF extraction |

---

## 📁 Repository Structure

```text
NITAverse/
├── backend/                  # FastAPI REST backend & RAG pipeline
│   ├── main.py               # API endpoints & LangChain query chain
│   └── check_db.py           # Vector database diagnostics & verification
├── frontend/                 # Interactive user interface
│   ├── app.py                # Streamlit web app with custom institute styling
│   ├── processor2.py         # AstraDB vector store & cached query helper
│   └── logo/                 # Institutional assets & badges
├── scripts/                  # Data collection & preprocessing pipeline
│   ├── web_url_crawler.py    # Recursive web crawler for nita.ac.in
│   ├── web_pdf_link_crawler.py # Discovery script for notice PDFs
│   ├── pdf_downloader.py     # Automated batch PDF downloader
│   ├── pdf_link_correcter.py # URL normalizer & dead-link handler
│   ├── file_cleaner_script.py# Text sanitization & boilerplate removal
│   ├── pdf_metadata_gen.py   # Schema generator for notices
│   ├── validate_dataset.py   # Schema & crawling inventory validation suite
│   ├── processor.py          # Unified chunking, embedding & ChromaDB indexing
│   └── processor2.py         # AstraDB JSON embedding pipeline
├── data/                     # Data stores (sample URLs & metadata schemas)
├── .streamlit/               # Streamlit dark theme configuration
│   └── config.toml
├── Dockerfile                # Containerized FastAPI backend setup
├── render.yaml               # Render cloud service blueprint
├── requirements.txt          # Production dependencies
├── .env.example              # Environment variables template
├── LICENSE                   # MIT License
└── README.md                 # Project documentation
```

---

## 🚀 Quickstart Guide

### 1. Clone the Repository
```bash
git clone https://github.com/ayushhh-here/NITAverse.git
cd NITAverse
```

### 2. Set Up Virtual Environment
```bash
python -m venv venv

# Windows
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Copy `.env.example` to `.env` and insert your Google Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```ini
GOOGLE_API_KEY=your_gemini_api_key_here
```

### 5. Run the Application

**Option A: Streamlit Web UI**
```bash
streamlit run frontend/app.py
```

**Option B: FastAPI Backend Service**
```bash
uvicorn backend.main:app --reload --port 8000
```
Interactive API documentation will be available at `http://localhost:8000/docs`.

---

## ☁️ Cloud Deployment

### 1. Deploy FastAPI Backend (Render / Docker)
- Connect this repository to [Render](https://render.com/) (uses `render.yaml` or `Dockerfile` automatically).
- Add `GOOGLE_API_KEY` in Environment Variables (and optionally `ALLOWED_ORIGINS` set to your Streamlit Cloud URL).
- On first startup, `backend/main.py` automatically populates ChromaDB from `data/processed/pdfs/pdf_metadata.json`.

### 2. Deploy Streamlit Frontend (Streamlit Community Cloud)
- Go to [share.streamlit.io](https://share.streamlit.io/), select `ayushhh-here/NITAverse`, and set **Main file path** to `frontend/app.py`.
- In **App Settings → Secrets**, add:
  ```toml
  BACKEND_URL = "https://your-nitaverse-api.onrender.com"
  ```

---

## 🗺️ Roadmap & Development Plan

- [x] **Day 1**: Project architecture, repository design & environment setup
- [x] **Day 2**: Web crawlers & portal URL discovery scripts
- [x] **Day 3**: PDF batch downloader & link correction utilities
- [x] **Day 4**: PDF text extraction and tabular parsing engine
- [x] **Day 5**: Text normalization and boilerplate removal pipeline
- [x] **Day 6**: Metadata extraction & structured JSON unification
- [x] **Day 7**: Pipeline validation & test benchmarks
- [x] **Day 8**: Document chunking strategy (`RecursiveCharacterTextSplitter`)
- [x] **Day 9**: Embedding generation & ChromaDB vector indexing
- [x] **Day 10**: Context-grounded Gemini 2.0 Flash RAG chain
- [x] **Day 11**: FastAPI backend service implementation
- [x] **Day 12**: Streamlit web interface with custom NITA branding
- [x] **Day 13**: Fallback handling & query response caching
- [x] **Day 14**: End-to-end integration, demo, and deployment

---

## 👤 Author

**Ayush**
- GitHub: [@ayushhh-here](https://github.com/ayushhh-here)
- Project: [NITAverse](https://github.com/ayushhh-here/NITAverse)

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
