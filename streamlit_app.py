"""
Streamlit UI for Production RAG System
Enables PDF upload and natural language Q&A with source citations.

Built by Dipak
"""
import time

import streamlit as st
import os
import requests

# Optional dotenv import - app will work without it
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # dotenv not installed - environment variables can be set directly
    pass

st.set_page_config(
    page_title="Intelligent Document Q&A | Dipak",
    page_icon="📚",
    layout="centered"
)

# Configure API base URL
def get_api_base() -> str:
    """Get FastAPI base URL from environment or default."""
    return os.getenv("FASTAPI_BASE_URL", "http://127.0.0.1:8000")


st.title("🚀 Intelligent Document Q&A System")
st.markdown("**Upload PDFs and ask questions with source citations**")
st.caption("Built by Dipak | Powered by FAISS vector search, sentence-transformers embeddings, and FastAPI")

# Sidebar with system info
with st.sidebar:
    st.header("System Info")
    st.markdown("""
    **Vector Store:** FAISS  
    **Embeddings:** sentence-transformers  
    **Backend:** FastAPI  
    **UI:** Streamlit  
    """)
    
    # Health check
    try:
        health_url = f"{get_api_base()}/api/health"
        health_resp = requests.get(health_url, timeout=2)
        if health_resp.status_code == 200:
            health_data = health_resp.json()
            st.success("✅ Backend Connected")
            st.caption(f"Vectors in store: {health_data.get('total_vectors', 0)}")
        else:
            st.warning("⚠️ Backend not responding")
    except:
        st.error("❌ Cannot connect to backend")
        st.caption("Make sure FastAPI server is running on port 8000")


# PDF Upload Section
st.divider()
st.header("📄 Upload PDF Documents")

uploaded = st.file_uploader("Choose a PDF file", type=["pdf"], accept_multiple_files=False)

# Chunking strategy selection
chunking_strategy = st.selectbox(
    "Chunking Strategy",
    options=["small", "medium", "large", "semantic"],
    index=1,
    help="""
    **Small (500/100)**: Precise retrieval, higher recall  
    **Medium (1000/200)**: Balanced approach, recommended  
    **Large (1500/300)**: Context preservation, higher precision  
    **Semantic (1000/250)**: Adaptive overlap for better continuity
    """
)

if uploaded is not None:
    if st.button("Upload and Ingest PDF", type="primary"):
        with st.spinner("Uploading and processing PDF..."):
            try:
                # Upload to FastAPI endpoint
                api_url = f"{get_api_base()}/api/upload-pdf"
                files = {"file": (uploaded.name, uploaded.getvalue(), "application/pdf")}
                params = {"chunking_strategy": chunking_strategy}
                
                response = requests.post(api_url, files=files, params=params, timeout=60)
                response.raise_for_status()
                
                result = response.json()
                
                st.success(f"✅ Successfully ingested: {uploaded.name}")
                st.json({
                    "Chunks ingested": result["chunks_ingested"],
                    "Processing time": f"{result['processing_time_seconds']}s",
                    "Strategy": result["chunking_strategy"]
                })
            except requests.exceptions.RequestException as e:
                st.error(f"Error uploading PDF: {str(e)}")
                st.caption("Make sure the FastAPI backend is running")


# Q&A Section
st.divider()
st.header("❓ Ask Questions")

# Query form
with st.form("rag_query_form"):
    question = st.text_input(
        "Your question",
        placeholder="Ask anything about your uploaded documents...",
        help="The system will search the vector store and provide an answer with source citations"
    )
    
    col1, col2 = st.columns(2)
    with col1:
        top_k = st.number_input(
            "Number of chunks to retrieve",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            help="More chunks = more context but potentially less focused answers"
        )
    with col2:
        use_llm = st.checkbox(
            "Use LLM for answer generation",
            value=True,
            help="If unchecked, returns raw retrieved context"
        )
    
    submitted = st.form_submit_button("🔍 Ask Question", type="primary")

    if submitted and question.strip():
        with st.spinner("Searching and generating answer..."):
            try:
                start_time = time.time()
                
                # Query FastAPI endpoint
                api_url = f"{get_api_base()}/api/query"
                params = {
                    "question": question.strip(),
                    "top_k": top_k,
                    "use_llm": use_llm
                }
                
                response = requests.post(api_url, params=params, timeout=30)
                response.raise_for_status()
                
                result = response.json()
                
                total_time = time.time() - start_time
                
                # Display answer
                st.subheader("💬 Answer")
                st.write(result["answer"])
                
                # Display sources
                if result.get("sources"):
                    st.subheader("📚 Source Citations")
                    for source in result["sources"]:
                        st.markdown(f"- {source}")
                
                # Display metadata
                with st.expander("Query Metadata"):
                    st.json({
                        "Processing time": f"{result.get('processing_time_seconds', total_time):.2f}s",
                        "Contexts retrieved": result["num_contexts"],
                        "Top-K": top_k,
                        "LLM used": use_llm
                    })
                
                # Performance indicator
                proc_time = result.get("processing_time_seconds", total_time)
                if proc_time < 2.0:
                    st.success(f"⚡ Query processed in {proc_time:.2f}s (< 2s target)")
                else:
                    st.info(f"⏱️ Query processed in {proc_time:.2f}s")
                    
            except requests.exceptions.RequestException as e:
                st.error(f"Error querying: {str(e)}")
                st.caption("Make sure the FastAPI backend is running and documents are uploaded")


# Footer
st.divider()
st.caption("Built by Dipak | FAISS Vector Search | sentence-transformers Embeddings | FastAPI Backend")
