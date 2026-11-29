import os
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load environment variables from the .env file
load_dotenv()

# --- 1. Initialize the Google Gemini LLM ---
google_api_key = os.getenv("GOOGLE_API_KEY")

# Use a fast and efficient model from the Gemini family
llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", google_api_key=google_api_key) if google_api_key else None

# Define the FastAPI application
app = FastAPI(
    title="NITAverse - Campus Virtual Assistant API",
    description="FastAPI backend for NIT Agartala RAG pipeline powered by Google Gemini.",
    version="1.0.0"
)

# Enable CORS for frontend integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models for request & response
class Query(BaseModel):
    user_query: str = Field(..., description="User query about NIT Agartala")

class ChatResponse(BaseModel):
    response: str
    sources: List[str] = Field(default_factory=list, description="Retrieved source notice URLs")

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
PERSIST_DIRECTORY = "./vector_db"
COLLECTION_NAME = "college_docs"

# Connect to the persisted ChromaDB collection
vector_db = Chroma(
    persist_directory=PERSIST_DIRECTORY,
    embedding_function=embedding_model,
    collection_name=COLLECTION_NAME
)

# --- 3. Define the Prompt Template ---
PROMPT_TEMPLATE = """
Answer the question based only on the following context:
{context}

---
Question: {question}
"""
prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)


@app.post("/chat", response_model=ChatResponse)
def get_chatbot_response(query: Query):
    """
    Receives a user query and returns a response from the RAG pipeline with source attribution.
    """
    if not llm:
        return ChatResponse(
            response="Google Gemini API key is missing. Please set GOOGLE_API_KEY in your .env file.",
            sources=[]
        )
    # 1. Retrieve the top 5 most relevant documents from the vector database.
    retrieved_docs = vector_db.similarity_search(query.user_query, k=5)
    
    # 2. Extract the text content from the retrieved documents to form the context.
    context_text = "\n\n---\n\n".join([doc.page_content for doc in retrieved_docs])
    sources = list(set([doc.metadata.get("source", "") for doc in retrieved_docs if doc.metadata.get("source")]))

    # ADD THESE LINES FOR DEBUGGING
    print("\n" + "="*50)
    print("--- CONTEXT SENT TO LLM ---")
    print(context_text)
    print("="*50 + "\n")

    # 3. Create the RAG chain using LangChain Expression Language (LCEL)
    rag_chain = prompt_template | llm | StrOutputParser()

    # 4. Invoke the chain with the user's query and the retrieved context
    final_response = rag_chain.invoke({
        "context": context_text,
        "question": query.user_query
    })
    
    # Return the LLM's final response with source links
    return ChatResponse(response=final_response, sources=sources)


# To run the API, navigate to the 'backend' directory in your terminal and run:
# uvicorn main:app --reload