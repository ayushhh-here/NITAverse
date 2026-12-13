import streamlit as st
import json
import os
import re
import time
import requests
from PIL import Image
from dotenv import load_dotenv

# --- Core Logic & Setup ---
load_dotenv()
try:
    BACKEND_URL = st.secrets.get("BACKEND_URL", os.getenv("BACKEND_URL", ""))
except Exception:
    BACKEND_URL = os.getenv("BACKEND_URL", "")

try:
    GOOGLE_API_KEY = st.secrets.get("GOOGLE_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
except Exception:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")

MODEL_CANDIDATES = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
]


@st.cache_resource(show_spinner=False)
def get_cloud_retriever():
    """Load the full compressed 4,796-doc knowledge base and build a fast TF-IDF retriever."""
    import gzip
    from sklearn.feature_extraction.text import TfidfVectorizer

    kb_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data", "processed", "cloud_kb.json.gz",
    )
    if not os.path.exists(kb_path):
        return None, None, []

    with gzip.open(kb_path, "rt", encoding="utf-8") as f:
        raw_docs = json.load(f)

    chunks = []
    for item in raw_docs:
        text = (item.get("page_content") or "").strip()
        src = (item.get("metadata") or {}).get("source", "")
        if not text:
            continue
        if len(text) <= 900:
            chunks.append((text, src))
        else:
            step = 750
            for start in range(0, len(text), step):
                part = text[start : start + 900].strip()
                if part:
                    chunks.append((part, src))

    texts = [c[0] for c in chunks]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english",
        max_df=0.25,
        max_features=60000,
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix, chunks


def query_embedded_cloud(normalized_query: str, history: list[dict]) -> tuple[str, list[str]]:
    """Run RAG over the full compressed knowledge base inside Streamlit Cloud."""
    if not GOOGLE_API_KEY:
        return "Google Gemini API key is missing. Add GOOGLE_API_KEY in Streamlit Secrets or .env.", []

    from sklearn.metrics.pairwise import cosine_similarity
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser

    vectorizer, matrix, chunks = get_cloud_retriever()
    if vectorizer is None or not chunks:
        return "Knowledge base archive (cloud_kb.json.gz) not found.", []

    search_query = normalized_query
    if history and len(normalized_query.split()) <= 6:
        prev_user = [t.get("content", "") for t in history if t.get("role") == "user"]
        if prev_user:
            search_query = f"{prev_user[-1]} {normalized_query}"

    abbr_map = {
        "cse": "computer science engineering",
        "ece": "electronics communication engineering",
        "ee": "electrical engineering",
        "me": "mechanical engineering",
        "ce": "civil engineering",
        "pe": "production engineering",
        "hod": "head of department",
    }
    expanded_terms = [abbr_map[w] for w in re.findall(r"[a-zA-Z]+", search_query.lower()) if w in abbr_map]
    if expanded_terms:
        search_query = f"{search_query} {' '.join(expanded_terms)}"

    q_vec = vectorizer.transform([search_query])
    scores = cosine_similarity(q_vec, matrix).ravel()
    top_indices = scores.argsort()[::-1][:12]

    docs = [chunks[i][0] for i in top_indices if scores[i] > 0]
    sources = [chunks[i][1] for i in top_indices if scores[i] > 0 and chunks[i][1]]
    if not docs:
        return "I could not find relevant information in the official NIT Agartala records.", []

    context_text = "\n\n---\n\n".join(docs)
    history_text = "\n".join(
        f"{t.get('role', 'user').capitalize()}: {t.get('content', '')[:300]}"
        for t in history[-4:]
    ) or "None"

    prompt_template = ChatPromptTemplate.from_template(
        """You are NITAverse, the official AI virtual assistant for NIT Agartala.
Use the following retrieved context from official NIT Agartala records (and recent conversation history if relevant) to answer the user's question clearly and helpfully.
Summarize all relevant details present in the context (such as faculty profiles, departments, programs, facilities, notices, or dates).
Only say "I could not find relevant information in the official NIT Agartala records." if the context contains nothing related to the question at all.

Recent Conversation:
{history}

Retrieved Context:
{context}

---
Question: {question}"""
    )

    last_err = None
    for model_name in MODEL_CANDIDATES:
        try:
            llm = ChatGoogleGenerativeAI(
                model=model_name,
                google_api_key=GOOGLE_API_KEY,
                max_retries=1,
                timeout=35,
            )
            chain = prompt_template | llm | StrOutputParser()
            answer = chain.invoke(
                {"history": history_text, "context": context_text, "question": normalized_query}
            )
            return answer, sources
        except Exception as err:
            last_err = err
            continue
    raise last_err or RuntimeError("All Gemini model candidates failed.")


@st.cache_data(ttl=3600, show_spinner=False)
def query_backend(normalized_query: str, history_json: str = "[]") -> tuple[str, list[str]]:
    """Query external FastAPI backend if available, otherwise run embedded cloud RAG."""
    history = json.loads(history_json)
    if BACKEND_URL:
        try:
            resp = requests.post(
                f"{BACKEND_URL}/chat",
                json={"user_query": normalized_query, "history": history},
                timeout=90,
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", ""), data.get("sources", [])
        except requests.exceptions.ConnectionError:
            pass
    return query_embedded_cloud(normalized_query, history)


def format_source_link(raw_source: str) -> str:
    """Convert raw file paths or URLs into clean, clickable Markdown links."""
    src = raw_source.strip()
    if src.startswith("http://") or src.startswith("https://"):
        safe_url = src.replace(" ", "%20")
        label = src.split("/")[-1] or src
        return f"[{label}]({safe_url})"

    filename = src.replace("\\", "/").split("/")[-1]
    cleaned = re.sub(r"^https?___(www_)?nita_ac_in_?", "", filename)
    cleaned = re.sub(r"\.txt$", "", cleaned)
    label = cleaned.replace("_", " ").strip() or "Official NITA Portal"
    if len(label) > 65:
        label = label[:62].rstrip() + "..."
    return f"[{label}](https://www.nita.ac.in/)"


def check_backend_health() -> tuple[str, str]:
    """Ping FastAPI /health endpoint or report embedded cloud RAG readiness."""
    if BACKEND_URL:
        try:
            resp = requests.get(f"{BACKEND_URL}/health", timeout=2)
            if resp.status_code == 200:
                data = resp.json()
                if data.get("llm_ready"):
                    return "🟢 Backend Ready", "#22C55E"
                return "🟡 API Key Missing", "#EAB308"
        except Exception:
            pass
    if GOOGLE_API_KEY:
        return "🟢 Cloud RAG Ready", "#22C55E"
    return "🟡 API Key Missing", "#EAB308"


def send_feedback(query_text: str, rating: str) -> bool:
    """Send user thumbs-up/down feedback to the backend analytics log."""
    try:
        resp = requests.post(
            f"{BACKEND_URL}/feedback",
            json={"query": query_text, "rating": rating},
            timeout=5,
        )
        return resp.status_code == 200
    except Exception:
        return False


def handle_user_query(prompt_text: str) -> None:
    """Append user query, fetch grounded RAG response, and store in session."""
    cleaned_prompt = prompt_text.strip()
    if not cleaned_prompt:
        return
    if len(cleaned_prompt) > 500:
        st.warning("Please keep your question under 500 characters.")
        return

    st.session_state.last_query = cleaned_prompt
    st.session_state.feedback_given = False
    recent_history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[1:][-4:]
    ]
    st.session_state.messages.append({"role": "user", "content": cleaned_prompt})
    with st.chat_message("user"):
        st.markdown(cleaned_prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching official NIT Agartala records..."):
            try:
                start_t = time.perf_counter()
                answer, sources = query_backend(cleaned_prompt, json.dumps(recent_history))
                st.session_state.last_latency = time.perf_counter() - start_t
                formatted_sources = list(dict.fromkeys(format_source_link(s) for s in sources))
                if formatted_sources:
                    source_links = "\n".join(f"- {src}" for src in formatted_sources[:3])
                    full_response = f"{answer}\n\n**Sources:**\n{source_links}"
                else:
                    full_response = answer
                st.markdown(full_response)
                st.session_state.messages.append({"role": "assistant", "content": full_response})
            except requests.exceptions.ConnectionError:
                error_message = "❌ Cannot reach backend API. Make sure FastAPI is running on http://127.0.0.1:8000."
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})
            except Exception as e:
                error_message = f"❌ Apologies, an error occurred while retrieving an answer: {e}"
                st.error(error_message)
                st.session_state.messages.append({"role": "assistant", "content": error_message})


# ---- Page Config & Dark Glassmorphism Theme ---- #
logo_img = Image.open("frontend/logo/nita-logo.png")
st.set_page_config(
    page_title="NITAverse — NIT Agartala AI Assistant",
    page_icon=logo_img,
    layout="wide",
)

st.markdown("""
<style>
    /* Global Dark Canvas with Ambient Cyan-Indigo Glow */
    .stApp {
        background: radial-gradient(circle at 20% 0%, rgba(56, 189, 248, 0.14), transparent 45%),
                    radial-gradient(circle at 80% 10%, rgba(129, 140, 248, 0.16), transparent 45%),
                    #090D16;
        color: #F8FAFC;
    }

    /* Sidebar Glass Panel */
    [data-testid="stSidebar"] {
        background-color: #0E1422;
        border-right: 1px solid rgba(255, 255, 255, 0.08);
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] .stMarkdown {
        color: #E2E8F0;
    }

    /* Hero Section */
    .hero-container {
        text-align: center;
        padding: 1.5rem 1rem 1.25rem 1rem;
        margin-bottom: 1.25rem;
    }
    .hero-pill {
        display: inline-block;
        padding: 0.35rem 1rem;
        border-radius: 999px;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.3);
        color: #38BDF8;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 2.8rem;
        font-weight: 800;
        line-height: 1.15;
        color: #FFFFFF;
        margin: 0 auto 0.6rem auto;
    }
    .hero-gradient {
        background: linear-gradient(90deg, #38BDF8 0%, #818CF8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-subtitle {
        color: #94A3B8;
        font-size: 1.02rem;
        max-width: 620px;
        margin: 0 auto 1.25rem auto;
    }

    /* Stats Row */
    .stats-row {
        display: flex;
        justify-content: center;
        gap: 2.5rem;
        flex-wrap: wrap;
        margin-top: 0.5rem;
    }
    .stat-item {
        text-align: center;
    }
    .stat-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #F8FAFC;
    }
    .stat-label {
        font-size: 0.72rem;
        letter-spacing: 0.08em;
        color: #64748B;
        text-transform: uppercase;
    }

    /* Quick Prompt Buttons */
    div.stButton > button {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.12);
        color: #E2E8F0;
        border-radius: 12px;
        padding: 0.6rem 0.9rem;
        font-size: 0.88rem;
        transition: all 0.2s ease;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, rgba(56, 189, 248, 0.18), rgba(129, 140, 248, 0.18));
        border-color: #38BDF8;
        color: #FFFFFF;
    }

    /* Glassmorphic Chat Messages */
    .stChatMessage {
        background: rgba(255, 255, 255, 0.035);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 14px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.85rem;
    }

    /* Chat Input Styling */
    [data-testid="stChatInput"] {
        background-color: #111827 !important;
        border: 1px solid rgba(56, 189, 248, 0.25) !important;
        border-radius: 14px !important;
    }
    [data-testid="stChatInput"] textarea,
    [data-testid="stChatInput"] input {
        color: #F8FAFC !important;
    }
</style>
""", unsafe_allow_html=True)

# --- Sidebar ---
with st.sidebar:
    st.image(logo_img, width=90)
    st.markdown("## NITAverse")
    st.caption("National Institute of Technology, Agartala")
    st.markdown("---")
    st.markdown(
        "AI-powered campus assistant built with **LangChain, ChromaDB, Google Gemini, FastAPI & Streamlit**."
    )
    st.markdown("---")
    status_label, status_color = check_backend_health()
    st.markdown(
        f"<div style='padding:0.45rem 0.75rem;border-radius:10px;"
        f"background:rgba(255,255,255,0.04);border:1px solid {status_color}40;"
        f"font-size:0.85rem;font-weight:600;color:#F8FAFC;'>{status_label}</div>",
        unsafe_allow_html=True,
    )
    if "last_latency" in st.session_state:
        st.caption(f"⚡ Last response: {st.session_state.last_latency:.2f}s")
    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = [{
            "role": "assistant",
            "content": "Namaste! I am **NITAverse**, your AI guide to NIT Agartala. Ask me anything about departments, admissions, hostels, or notices!"
        }]
        st.rerun()
    st.markdown("---")
    st.caption("Developed by Ayush (@ayushhh-here)")

# --- Main Hero Banner ---
st.markdown("""
<div class="hero-container">
    <div class="hero-pill">● POWERED BY GEMINI AI</div>
    <div class="hero-title">
        Campus Answers.<br>
        <span class="hero-gradient">Curated For NIT Agartala.</span>
    </div>
    <p class="hero-subtitle">
        Ask questions across official circulars, department pages, academic calendars, and hostel rules — grounded in verified institute records.
    </p>
    <div class="stats-row">
        <div class="stat-item">
            <div class="stat-value">5,267+</div>
            <div class="stat-label">URLs Indexed</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">4,288+</div>
            <div class="stat-label">Official Notices</div>
        </div>
        <div class="stat-item">
            <div class="stat-value">10,485+</div>
            <div class="stat-label">Knowledge Chunks</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# --- Quick Starter Prompts ---
st.markdown("##### Quick Topics")
col1, col2, col3, col4 = st.columns(4)
quick_prompts = [
    (col1, "🎓 Production Engg", "Tell me about the Production Engineering department"),
    (col2, "🏠 Hostel Admission", "What are the hostel admission rules at NIT Agartala?"),
    (col3, "📚 B.Tech Admissions", "What is the B.Tech admission process at NIT Agartala?"),
    (col4, "📅 Academic Calendar", "Share details about the NIT Agartala academic calendar"),
]

# Initialize session messages if not present
if "messages" not in st.session_state:
    st.session_state.messages = [{
        "role": "assistant",
        "content": "Namaste! I am **NITAverse**, your AI guide to NIT Agartala. Ask me anything about departments, admissions, hostels, or notices!"
    }]

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Feedback controls for the latest assistant response
if len(st.session_state.messages) > 1 and st.session_state.messages[-1]["role"] == "assistant":
    if not st.session_state.get("feedback_given"):
        fb_col1, fb_col2, _ = st.columns([1, 1, 6])
        last_q = st.session_state.get("last_query", "")
        with fb_col1:
            if st.button("👍 Helpful", key="fb_up"):
                send_feedback(last_q, "up")
                st.session_state.feedback_given = True
                st.rerun()
        with fb_col2:
            if st.button("👎 Needs Work", key="fb_down"):
                send_feedback(last_q, "down")
                st.session_state.feedback_given = True
                st.rerun()
    else:
        st.caption("Thanks for your feedback!")

# Handle Quick Prompt Clicks
selected_quick_prompt = None
for col, label, query_text in quick_prompts:
    with col:
        if st.button(label, use_container_width=True):
            selected_quick_prompt = query_text

if selected_quick_prompt:
    handle_user_query(selected_quick_prompt)

# Handle Chat Input
if prompt := st.chat_input("Ask about departments, faculty, hostels, or notices..."):
    handle_user_query(prompt)
