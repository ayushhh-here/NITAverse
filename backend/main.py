import os
import json
from datetime import datetime, timezone
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from dotenv import load_dotenv
from typing import List, Optional

# --- Core RAG Imports ---
try:
    from langchain_chroma import Chroma  # type: ignore
except ImportError:
    from langchain_community.vectorstores import Chroma  # type: ignore

try:
    from langchain_huggingface import HuggingFaceEmbeddings  # type: ignore
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings  # type: ignore

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from the .env file
load_dotenv()

# --- 1. Initialize the Google Gemini LLM ---
google_api_key = os.getenv("GOOGLE_API_KEY")

MODEL_CANDIDATES = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]

# Initialize primary and fallback Gemini models with fast fail-over
llm_candidates = [
    ChatGoogleGenerativeAI(
        model=model_name,
        google_api_key=google_api_key,
        max_retries=1,
        timeout=20,
    )
    for model_name in MODEL_CANDIDATES
] if google_api_key else []
llm = llm_candidates[0] if llm_candidates else None

# Define the FastAPI application
app = FastAPI(
    title="NITAverse - Campus Virtual Assistant API",
    description="FastAPI backend for NIT Agartala RAG pipeline powered by Google Gemini.",
    version="1.0.0"
)

# Enable CORS for frontend integration (configurable via ALLOWED_ORIGINS)
allowed_origins = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request & response
class Query(BaseModel):
    user_query: str = Field(..., description="User query about NIT Agartala")
    history: List[dict] = Field(default_factory=list, description="Recent conversation turns for follow-up context")

class ChatResponse(BaseModel):
    response: str
    sources: List[str] = Field(default_factory=list, description="Retrieved source notice URLs")

class FeedbackRequest(BaseModel):
    query: str = Field(..., description="User query that was evaluated")
    rating: str = Field(..., pattern="^(up|down)$", description="Feedback rating: up or down")

MAX_QUERY_CHARS = 500
FEEDBACK_LOG_PATH = os.path.join(os.path.dirname(__file__), "feedback.log")


def deduplicate_sources(docs) -> List[str]:
    """Deduplicate retrieved source paths/URLs normalizing www vs non-www variants."""
    seen = set()
    unique_sources = []
    for doc in docs:
        src = doc.metadata.get("source", "").strip()
        if not src:
            continue
        norm_key = src.lower().replace("www.", "").replace("www_", "")
        if norm_key not in seen:
            seen.add(norm_key)
            unique_sources.append(src)
    return unique_sources

@app.get("/")
def read_root():
    return {
        "service": "NITAverse Campus Assistant API",
        "status": "running",
        "docs": "/docs"
    }

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "vector_store": COLLECTION_NAME,
        "llm_ready": bool(llm)
    }

# --- 2. Setup the rest of the RAG pipeline (Embeddings and VectorDB) ---
# Use the same embedding model used during data processing
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
# embedding_model = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# Set up ChromaDB client to connect to your existing collection
PERSIST_DIRECTORY = os.path.join(os.path.dirname(__file__), "vector_db")
COLLECTION_NAME = "college_docs"

# Connect to the persisted ChromaDB collection
vector_db = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_model,
    collection_name=COLLECTION_NAME
)


def ensure_vector_store_populated() -> None:
    """Auto-index notice metadata on startup if vector_db is empty (e.g. cloud deployment)."""
    try:
        if vector_db._collection.count() > 0:
            return
    except Exception:
        return

    metadata_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "processed", "pdfs", "pdf_metadata.json",
    )
    if not os.path.exists(metadata_path):
        return

    with open(metadata_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    docs = [
        Document(
            page_content=f"Title: {item.get('title', '')}\nDescription: {item.get('description', '')}",
            metadata={"source": item.get("url", "")},
        )
        for item in records
        if item.get("title") or item.get("description")
    ]
    batch_size = 500
    for i in range(0, len(docs), batch_size):
        vector_db.add_documents(docs[i : i + batch_size])


ensure_vector_store_populated()

# --- 3. Define the Prompt Template & Query Cache ---
PROMPT_TEMPLATE = """
You are NITAverse, the official AI virtual assistant for NIT Agartala.
Use the following retrieved context from official NIT Agartala records (and recent conversation history if relevant) to answer the user's question clearly and helpfully.
Summarize all relevant details present in the context (such as programs, facilities, faculty, notices, or dates).
Only say "I could not find relevant information in the official NIT Agartala records." if the context contains nothing related to the question at all.

Recent Conversation:
{history}

Retrieved Context:
{context}

---
Question: {question}
"""
prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

# Simple in-memory LRU-style cache for repeated standalone campus queries
RESPONSE_CACHE: dict[str, ChatResponse] = {}
MAX_CACHE_SIZE = 128


@app.post("/chat", response_model=ChatResponse)
def get_chatbot_response(query: Query):
    """
    Receives a user query and optional history, returning a cached or freshly generated RAG response.
    """
    cleaned_query = query.user_query.strip()
    if not cleaned_query:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")
    if len(cleaned_query) > MAX_QUERY_CHARS:
        raise HTTPException(status_code=400, detail=f"Query exceeds maximum length of {MAX_QUERY_CHARS} characters.")

    if not llm:
        return ChatResponse(
            response="Google Gemini API key is missing. Please set GOOGLE_API_KEY in your .env file.",
            sources=[]
        )

    recent_history = query.history[-4:] if query.history else []
    history_text = "\n".join(
        f"{turn.get('role', 'user').capitalize()}: {turn.get('content', '')[:300]}"
        for turn in recent_history
    ) or "None"

    cache_key = cleaned_query.lower() if not recent_history else ""
    if cache_key and cache_key in RESPONSE_CACHE:
        return RESPONSE_CACHE[cache_key]

    try:
        # Enrich short follow-up queries with the previous user turn for better retrieval
        search_query = cleaned_query
        if recent_history and len(cleaned_query.split()) <= 6:
            prev_user_msgs = [t.get("content", "") for t in recent_history if t.get("role") == "user"]
            if prev_user_msgs:
                search_query = f"{prev_user_msgs[-1]} {cleaned_query}"

        # 1. Retrieve the top 8 most relevant documents from the vector database.
        retrieved_docs = vector_db.similarity_search(search_query, k=8)

        if not retrieved_docs:
            return ChatResponse(
                response="I could not find any matching records or notices in the NIT Agartala knowledge base for your query.",
                sources=[]
            )

        # 2. Extract the text content from the retrieved documents to form the context.
        context_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])
        sources = deduplicate_sources(retrieved_docs)

        # 3. Invoke the RAG chain with automatic model fallback on transient quota/demand errors
        final_response = None
        last_error = None
        for candidate_llm in llm_candidates:
            try:
                rag_chain = prompt_template | candidate_llm | StrOutputParser()
                final_response = rag_chain.invoke({
                    "history": history_text,
                    "context": context_text,
                    "question": cleaned_query
                })
                break
            except Exception as model_err:
                last_error = model_err
                continue

        if final_response is None:
            raise last_error or RuntimeError("All Gemini model candidates failed.")

        result = ChatResponse(response=final_response, sources=sources)

        if cache_key:
            if len(RESPONSE_CACHE) >= MAX_CACHE_SIZE:
                RESPONSE_CACHE.pop(next(iter(RESPONSE_CACHE)))
            RESPONSE_CACHE[cache_key] = result

        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG pipeline error: {str(e)}")


@app.post("/feedback")
def submit_feedback(feedback: FeedbackRequest):
    """Record user thumbs-up/down feedback for lightweight query analytics."""
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": feedback.query[:MAX_QUERY_CHARS],
        "rating": feedback.rating,
    }
    with open(FEEDBACK_LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return {"status": "recorded"}


# To run the API, navigate to the 'backend' directory in your terminal and run:
# uvicorn main:app --reload