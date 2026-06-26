"""
RAG Pipeline using LangChain and Ollama.

This module implements a complete RAG (Retrieval-Augmented Generation) pipeline:
- Document chunking with RecursiveCharacterTextSplitter
- Embeddings with HuggingFace sentence-transformers
- Vector storage with ChromaDB
- LLM integration with Ollama via OpenAI-compatible API
- Retrieval and answer generation
"""

from typing import List, Dict
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document



class RAGPipeline:
    """
    Complete RAG pipeline using LangChain components.

    This class orchestrates:
    1. Document ingestion and chunking
    2. Embedding generation
    3. Vector storage in ChromaDB
    4. Retrieval of relevant documents
    5. LLM-based answer generation using Ollama
    """

    def __init__(self, model_name: str = "llama3", ollama_base_url: str = "http://localhost:11434/v1"):
        """
        Initialize the RAG pipeline with all necessary components.

        Args:
            model_name: Name of the Ollama model to use (e.g., "llama3", "llama2", "mistral")
            ollama_base_url: Base URL for Ollama's OpenAI-compatible API
        """
        print("Initializing RAG Pipeline...")

        # Initialize embeddings (HuggingFace sentence-transformers)
        print("Loading embeddings model (sentence-transformers/all-MiniLM-L6-v2)...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        # Initialize text splitter (RecursiveCharacterTextSplitter)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            length_function=len
        )

        # Initialize LLM (Ollama via OpenAI-compatible API)
        print(f"Connecting to Ollama at {ollama_base_url} (model: {model_name})...")
        self.llm = ChatOpenAI(
            model=model_name,
            base_url=ollama_base_url,
            api_key="not-needed",  # Ollama doesn't require API key
            temperature=0  # For consistent, deterministic answers
        )

        # Vector store (will be initialized after document ingestion)
        self.vectordb = None

        # Prompt template for RAG
        self.prompt_template = PromptTemplate(
            template="""You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say: "I don't know."

Context:
{context}

Question:
{question}

Answer clearly and cite the source when possible:""",
            input_variables=["context", "question"]
        )

        print("✓ RAG Pipeline initialized successfully")

    def ingest_documents(self, documents: List[Document]) -> Dict:
        """
        Ingest documents into the RAG system.

        This method:
        1. Chunks documents using RecursiveCharacterTextSplitter
        2. Generates embeddings for all chunks
        3. Stores embeddings in ChromaDB

        Args:
            documents: List of LangChain Document objects

        Returns:
            Dictionary with ingestion statistics
        """
        if not documents:
            print("Warning: No documents provided for ingestion")
            return {"total_chunks": 0, "total_docs": 0}

        print("\n" + "="*60)
        print("INGESTING DOCUMENTS INTO RAG SYSTEM")
        print("="*60)

        # Step 1: Chunk documents
        print(f"\n📝 Chunking {len(documents)} document(s)...")
        chunks = self.text_splitter.split_documents(documents)
        print(f"✓ Created {len(chunks)} chunks")

        # Step 2: Create vector store from chunks
        print(f"\n🔢 Generating embeddings and storing in ChromaDB...")

        # Create or update Chroma vector store
        self.vectordb = Chroma.from_documents(
            documents=chunks,
            embedding=self.embeddings,
            persist_directory="./chroma_db"
        )

        print(f"✓ Stored {len(chunks)} chunks in ChromaDB")

        # Get statistics
        stats = {
            "total_chunks": len(chunks),
            "total_docs": len(documents)
        }

        print("\n" + "="*60)
        print(f"INGESTION COMPLETE: {stats['total_chunks']} chunks from {stats['total_docs']} documents")
        print("="*60 + "\n")

        return stats

    def ask_with_rag(self, question: str, k: int = 4) -> Dict:
        """
        Answer a question using RAG (retrieval + generation).

        This is the main RAG workflow:
        1. Retrieve top-k relevant chunks from vector store
        2. Format chunks into context
        3. Create prompt with context and question
        4. Generate answer using Ollama LLM

        Args:
            question: User's question
            k: Number of chunks to retrieve (default: 4)

        Returns:
            Dictionary with:
            - answer: Generated answer from LLM
            - source_docs: Retrieved documents used as context
            - context: Formatted context string
        """
        if self.vectordb is None:
            return {
                "answer": "Error: No documents have been ingested yet. Please ingest documents first.",
                "source_docs": [],
                "context": ""
            }

        print(f"\n🔍 RAG Query: {question}")
        print("-" * 60)

        # Step 1: Retrieve relevant documents
        print(f"Retrieving top-{k} relevant chunks...")
        retriever = self.vectordb.as_retriever(search_kwargs={"k": k})
        source_docs = retriever.invoke(question)

        print(f"✓ Retrieved {len(source_docs)} documents")

        # Step 2: Format context from retrieved documents
        context_parts = []
        for i, doc in enumerate(source_docs, 1):
            source = doc.metadata.get('source', 'Unknown')
            context_parts.append(f"[{i}] (Source: {source})\n{doc.page_content}")

        context = "\n\n".join(context_parts)

        # Step 3: Create prompt using template
        prompt = self.prompt_template.format(context=context, question=question)

        # Step 4: Generate answer using Ollama LLM
        print("Generating answer with Ollama...")
        try:
            response = self.llm.invoke(prompt)
            answer = response.content

            print(f"✓ Answer generated")
            print("-" * 60)

            return {
                "answer": answer,
                "source_docs": source_docs,
                "context": context
            }

        except Exception as e:
            error_msg = f"Error calling Ollama: {str(e)}\n\n"
            error_msg += "Troubleshooting:\n"
            error_msg += "1. Make sure Ollama is running (run 'ollama serve')\n"
            error_msg += "2. Verify the model is installed (run 'ollama pull llama3')\n"
            error_msg += "3. Check connection to http://localhost:11434"

            return {
                "answer": error_msg,
                "source_docs": source_docs,
                "context": context
            }

    def ask_without_rag(self, question: str) -> Dict:
        """
        Answer a question WITHOUT RAG (direct LLM call, no retrieval).

        This is used for comparison to demonstrate the value of RAG.
        Without context from documents, the LLM can only provide
        generic answers or admit it doesn't have specific information.

        Args:
            question: User's question

        Returns:
            Dictionary with:
            - answer: Generated answer from LLM (without context)
        """
        print(f"\n🚫 Non-RAG Query: {question}")
        print("-" * 60)
        print("Generating answer WITHOUT retrieval (no context)...")

        try:
            # Call LLM directly with just the question (no context)
            response = self.llm.invoke(question)
            answer = response.content

            print(f"✓ Answer generated (without RAG)")
            print("-" * 60)

            return {"answer": answer}

        except Exception as e:
            error_msg = f"Error calling Ollama: {str(e)}\n\n"
            error_msg += "Troubleshooting:\n"
            error_msg += "1. Make sure Ollama is running (run 'ollama serve')\n"
            error_msg += "2. Verify the model is installed (run 'ollama pull llama3')\n"
            error_msg += "3. Check connection to http://localhost:11434"

            return {"answer": error_msg}

    def get_stats(self) -> Dict:
        """
        Get statistics about the current vector store.

        Returns:
            Dictionary with vector store statistics
        """
        if self.vectordb is None:
            return {
                "total_chunks": 0,
                "status": "No documents ingested"
            }

        # Get collection statistics
        collection = self.vectordb._collection
        count = collection.count()

        return {
            "total_chunks": count,
            "status": "Ready" if count > 0 else "Empty"
        }

    def test_ollama_connection(self) -> Dict:
        """
        Test connection to Ollama.

        Returns:
            Dictionary with connection status
        """
        try:
            # Try a simple call to Ollama
            response = self.llm.invoke("Hello")
            return {
                "status": "connected",
                "message": "✓ Ollama is running and responsive"
            }
        except Exception as e:
            return {
                "status": "error",
                "message": f"✗ Cannot connect to Ollama: {str(e)}"
            }
