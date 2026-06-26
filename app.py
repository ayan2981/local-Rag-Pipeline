"""
Streamlit UI for LangChain + Ollama RAG System.

This application provides:
- Document ingestion (PDF, Image, Web)
- RAG-powered question answering with Ollama
- Side-by-side comparison: RAG vs non-RAG
- Real-time answer generation
"""

import streamlit as st
import os
import tempfile
from load_documents import load_all_documents
from rag_pipeline import RAGPipeline


# Page configuration
st.set_page_config(
    page_title="LangChain + Ollama RAG System",
    page_icon="🦙",
    layout="wide"
)

# Initialize session state
if 'rag_pipeline' not in st.session_state:
    st.session_state.rag_pipeline = None
    st.session_state.documents_loaded = False
    st.session_state.ollama_model = "llama3"


def initialize_pipeline():
    """Initialize the RAG pipeline."""
    try:
        with st.spinner(f"Initializing RAG Pipeline with Ollama ({st.session_state.ollama_model})..."):
            st.session_state.rag_pipeline = RAGPipeline(
                model_name=st.session_state.ollama_model
            )
        return True
    except Exception as e:
        st.error(f"Error initializing pipeline: {str(e)}")
        return False


# Main title
st.title("🦙 LangChain + Ollama RAG System")
st.markdown("")

# Sidebar for configuration and document ingestion
st.sidebar.title("⚙️ Configuration")

# Model selection
available_models = ["llama3", "llama2", "mistral", "phi", "gemma"]
st.session_state.ollama_model = st.sidebar.selectbox(
    "Ollama Model",
    available_models,
    index=0,
    help="Select which Ollama model to use. Make sure it's installed: ollama pull <model>"
)

# Initialize pipeline button
if st.sidebar.button("🚀 Initialize RAG Pipeline", type="primary"):
    if initialize_pipeline():
        st.sidebar.success("✓ Pipeline initialized!")

        # Test Ollama connection
        if st.session_state.rag_pipeline:
            connection_test = st.session_state.rag_pipeline.test_ollama_connection()
            if connection_test['status'] == 'connected':
                st.sidebar.success(connection_test['message'])
            else:
                st.sidebar.error(connection_test['message'])

# Show pipeline status
if st.session_state.rag_pipeline is not None:
    stats = st.session_state.rag_pipeline.get_stats()
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 System Status")
    st.sidebar.markdown(f"**Status:** {stats['status']}")
    st.sidebar.markdown(f"**Chunks in DB:** {stats['total_chunks']}")

# Document ingestion section
if st.session_state.rag_pipeline is not None:
    st.sidebar.markdown("---")
    st.sidebar.title("📚 Document Upload")
    st.sidebar.markdown("Upload your documents to build the knowledge base.")

    # PDF Upload
    st.sidebar.subheader("📄 PDF Documents")
    pdf_files = st.sidebar.file_uploader(
        "Upload PDF files",
        type=['pdf'],
        accept_multiple_files=True,
        key="pdf_uploader"
    )

    # Image Upload
    st.sidebar.subheader("🖼️ Images")
    image_files = st.sidebar.file_uploader(
        "Upload images",
        type=['png', 'jpg', 'jpeg'],
        accept_multiple_files=True,
        key="image_uploader"
    )
    st.sidebar.caption("⚠️ OCR requires pytesseract")

    # Web URLs
    st.sidebar.subheader("🌐 Web Articles")
    web_urls_input = st.sidebar.text_area(
        "Enter URLs (one per line)",
        height=100,
        key="web_urls"
    )

    # Ingest button
    st.sidebar.markdown("---")
    if st.sidebar.button("📥 Upload", type="primary"):
        # Parse web URLs
        web_urls = [url.strip() for url in web_urls_input.split('\n') if url.strip()]

        # Check if any documents are provided
        if not pdf_files and not image_files and not web_urls:
            st.sidebar.error("Please provide at least one document!")
        else:
            with st.spinner("Loading and processing documents..."):
                # Save uploaded files temporarily
                pdf_paths = []
                image_paths = []

                # Create temp directory
                temp_dir = tempfile.mkdtemp()

                # Save PDF files
                for pdf_file in pdf_files:
                    pdf_path = os.path.join(temp_dir, pdf_file.name)
                    with open(pdf_path, 'wb') as f:
                        f.write(pdf_file.read())
                    pdf_paths.append(pdf_path)

                # Save image files
                for image_file in image_files:
                    image_path = os.path.join(temp_dir, image_file.name)
                    with open(image_path, 'wb') as f:
                        f.write(image_file.read())
                    image_paths.append(image_path)

                # Load documents using LangChain loaders
                try:
                    documents = load_all_documents(
                        pdf_paths=pdf_paths,
                        image_paths=image_paths,
                        urls=web_urls
                    )

                    if documents:
                        # Ingest into RAG pipeline
                        stats = st.session_state.rag_pipeline.ingest_documents(documents)

                        st.session_state.documents_loaded = True

                        # Display success message
                        st.sidebar.success("✓ Documents ingested successfully!")
                        st.sidebar.markdown(f"""
                        **Ingestion Statistics:**
                        - Total Documents: {stats['total_docs']}
                        - Total Chunks: {stats['total_chunks']}
                        """)
                    else:
                        st.sidebar.error("No documents were successfully loaded!")

                except Exception as e:
                    st.sidebar.error(f"Error during ingestion: {str(e)}")

else:
    st.sidebar.info("👆 Click 'Initialize RAG Pipeline' to get started!")

# Main content area
st.markdown("---")

# Check if system is ready
if st.session_state.rag_pipeline is None:
    st.warning("⚠️ Please initialize the RAG pipeline in the sidebar first.")
    st.markdown("""
    ### Getting Started:

    1. **Initialize Pipeline**: Click "Initialize RAG Pipeline" in the sidebar
    2. **Ingest Documents**: Upload PDFs, images, or enter web URLs
    3. **Ask Questions**: Use the tabs below to query with/without RAG

    ### Prerequisites:
    - Ollama must be installed and running
    - At least one model must be pulled (e.g., `ollama pull llama3`)
    - Check connection: `curl http://localhost:11434`
    """)

elif not st.session_state.documents_loaded:
    st.info("📚 Please upload some documents before asking questions.")
    st.markdown("""
    ### Next Step:

    Use the sidebar to upload documents:
    - **PDFs**: Company policies, research papers, etc.
    - **Images**: Scanned documents (requires OCR)
    - **Web Articles**: Blog posts, documentation, etc.
    """)

else:
    # Main tabs for querying
    tab1, tab2 = st.tabs(["✅ Ask with RAG", "❌ Ask without RAG (Comparison)"])

    # TAB 1: With RAG
    with tab1:
        st.header("Ask a Question (With RAG)")

        st.markdown("""
        This mode uses **Retrieval-Augmented Generation**:
        1. Your question is embedded and used to search the database base
        2. Relevant chunks are retrieved from ChromaDB
        3. Context is provided to Ollama
        4. Ollama generates an answer based on the retrieved context
        """)

        col1, col2 = st.columns([3, 1])

        with col1:
            question_rag = st.text_input(
                "Your Question:",
                key="question_rag",
                placeholder="e.g., What is the company's remote work policy?"
            )

        with col2:
            k_value = st.slider("Retrieve k chunks:", 1, 10, 4, key="k_rag")

        if st.button("🔍 Run RAG", type="primary"):
            if not question_rag:
                st.error("Please enter a question!")
            else:
                with st.spinner("Retrieving context and generating answer with Ollama..."):
                    try:
                        result = st.session_state.rag_pipeline.ask_with_rag(
                            question_rag,
                            k=k_value
                        )

                        # Display retrieved context
                        st.subheader("📑 Retrieved Context")
                        st.markdown("These are the most relevant chunks from your database base:")

                        for i, doc in enumerate(result['source_docs'], 1):
                            with st.expander(f"Chunk {i} - {doc.metadata.get('source', 'Unknown')}"):
                                st.markdown(f"**Source:** {doc.metadata.get('source', 'Unknown')}")
                                st.markdown(f"**Type:** {doc.metadata.get('type', 'unknown')}")
                                st.markdown("**Content:**")
                                st.text(doc.page_content)

                        # Display answer
                        st.markdown("---")
                        st.subheader("💬 Answer from Ollama (with RAG)")
                        st.success(result['answer'])

                        st.info(f"📚 Answer is based on {len(result['source_docs'])} retrieved chunks from your database.")

                    except Exception as e:
                        st.error(f"Error during RAG query: {str(e)}")

    # TAB 2: Without RAG (Comparison)
    with tab2:
        st.header("Ask a Question (Without RAG)")

        st.markdown("""
        This mode demonstrates what happens **WITHOUT** RAG:
        1. Your question is sent directly to Ollama
        2. No retrieval, no context from your database
        3. Ollama can only use its training data
        """)

        st.warning("⚠️ **Without context from your documents, Ollama cannot provide specific answers about your data.**")

        question_no_rag = st.text_input(
            "Your Question (No RAG):",
            key="question_no_rag",
            placeholder="e.g., What is the company's remote work policy?"
        )

        if st.button("🚫 Run without RAG", type="secondary"):
            if not question_no_rag:
                st.error("Please enter a question!")
            else:
                with st.spinner("Generating answer with Ollama (no context)..."):
                    try:
                        result = st.session_state.rag_pipeline.ask_without_rag(question_no_rag)

                        st.markdown("---")
                        st.subheader("💬 Answer from Ollama (without RAG)")
                        st.error(result['answer'])

                        st.warning("⚠️ This answer was generated WITHOUT access to your documents. "
                                 "It may be generic, incomplete, or incorrect for your specific context.")

                    except Exception as e:
                        st.error(f"Error during non-RAG query: {str(e)}")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: gray;'>
<p><strong>LangChain + Ollama RAG System</strong></p>
<p>Framework: LangChain | Embeddings: HuggingFace sentence-transformers | Vector Store: ChromaDB | LLM: Ollama (local)</p>
</div>
""", unsafe_allow_html=True)
