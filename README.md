# Privacy-First Local RAG Pipeline 🔒

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Ollama](https://img.shields.io/badge/Ollama-000000?style=for-the-badge&logo=ollama&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

A fully local Retrieval-Augmented Generation (RAG) system that allows users to chat with their documents (PDFs, images, web URLs) without sending sensitive data to external APIs like OpenAI.

By leveraging local LLMs via Ollama and a local ChromaDB vector store, this pipeline ensures 100% data privacy while providing highly accurate, context-aware responses.

## 🚀 Business Value & Use Cases

- **Data Privacy:** Query confidential internal HR documents, financial reports, or proprietary codebases with zero risk of data leakage.
- **Cost Efficiency:** Runs entirely on local compute, eliminating recurring API token costs.
- **Side-by-Side Evaluation:** Built-in UI feature to instantly compare standard LLM responses against context-augmented RAG responses to evaluate hallucination reduction.

---

## ⚙️ Architecture & Tech Stack

- **Frontend:** Streamlit (interactive chat UI and document upload)
- **Orchestration:** LangChain
- **Embeddings & Vector Database:** ChromaDB
- **Local LLM Server:** Ollama (running models like Llama 3 or Mistral locally)
- **Document Loaders:** PyPDFLoader, WebBaseLoader, PIL + pytesseract

```text
┌─────────────────────────────────────────────────────────┐
│                   DOCUMENT INGESTION                    │
└─────────────────────────────────────────────────────────┘

PDFs → PyPDFLoader ────┐
Images → PIL + OCR ────┼──→ LangChain Documents
Web URLs → WebBaseLoader ─┘
                          ↓
          RecursiveCharacterTextSplitter
            (chunk_size=500, overlap=100)
                          ↓
         HuggingFaceEmbeddings (all-MiniLM-L6-v2)
                          ↓
              Chroma Vector Store
          (persist_directory="./chroma_db")

┌─────────────────────────────────────────────────────────┐
│                      RAG QUERY FLOW                     │
└─────────────────────────────────────────────────────────┘

User Question
      ↓
Embed Query (HuggingFaceEmbeddings)
      ↓
Chroma.similarity_search(k=4)
      ↓
Retrieve Top-K Chunks
      ↓
Format Context with Sources
      ↓
PromptTemplate (context + question)
      ↓
ChatOpenAI → Ollama (http://localhost:11434/v1)
      ↓
Generated Answer + Source Citations
```

## Project Structure

```text
local-Rag-Pipeline/
├─ app.py                 # Streamlit web interface & main entry point
├─ load_documents.py      # LangChain document loaders (PDF, image, web)
├─ rag_pipeline.py        # Core RAG logic with LangChain + Ollama
├─ requirements.txt       # Python dependencies
├─ README.md              # This file
└─ chroma_db/             # ChromaDB storage (auto-created on first run)
```

Place your source documents in a `data/` folder at the project root if you want to pre-organize them, though the UI supports direct uploads.

---

## Prerequisites

### 1. Python 3.8+

```bash
python --version
# Should be 3.8 or higher (3.10+ recommended)
```

### 2. Ollama (Local LLM)

**Install Ollama:**

- **macOS/Linux:**
  ```bash
  curl https://ollama.ai/install.sh | sh
  ```

- **Windows:**
  Download installer from [https://ollama.ai/download](https://ollama.ai/download)

**Verify Installation:**
```bash
ollama --version
```

**Pull a Model:**
```bash
# Recommended: llama3 (fast and capable)
ollama pull llama3

# Alternatives:
ollama pull llama2
ollama pull mistral
ollama pull phi
```

**Start Ollama Service:**
```bash
# macOS/Linux (usually runs as background service automatically)
ollama serve

# Windows (runs automatically after installation)
# Verify it's running:
curl http://localhost:11434
```

**Expected response:**
```
Ollama is running
```

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ayan2981/local-Rag-Pipeline.git
cd local-Rag-Pipeline
```

### 2. (Optional but Recommended) Create a Virtual Environment

```bash
# macOS / Linux
python3 -m venv venv
source venv/bin/activate

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Windows (cmd)
python -m venv venv
venv\Scripts\activate.bat
```

### 3. Install Python Dependencies

```bash
pip install -r requirements.txt
```

This installs:
- `langchain==0.1.0` - RAG framework
- `langchain-community==0.0.10` - Community integrations
- `langchain-openai==0.0.2` - OpenAI-compatible LLM interface
- `chromadb==0.4.22` - Vector database
- `pypdf==4.0.1` - PDF processing
- `sentence-transformers==2.2.2` - Local embeddings
- `streamlit==1.29.0` - Web UI
- `tiktoken==0.5.1` - Token counting
- `openai==1.6.1` - OpenAI client (used for Ollama compatibility)
- `python-dotenv==1.0.0` - Environment variables

> If you add new Python packages later, update `requirements.txt` with:
> ```bash
> pip freeze > requirements.txt
> ```

### 4. (Optional) Install Tesseract OCR for Image Text Extraction

**Only needed if you want to extract text from images.**

- **Windows:** Download from [https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)
- **macOS:** `brew install tesseract`
- **Linux:** `sudo apt-get install tesseract-ocr`

Then install Python wrapper:
```bash
pip install pytesseract
```

---

## Usage

### Step 1: Run the Application

```bash
streamlit run app.py
```

This will open a web browser at `http://localhost:8501`

### Step 2: Initialize RAG Pipeline

1. In the sidebar, select your **Ollama Model** (default: llama3)
2. Click **"🚀 Initialize RAG Pipeline"**
3. Wait for initialization (loads embedding model and connects to Ollama)
4. You should see "✓ Pipeline initialized!" and "✓ Ollama is running and responsive"

### Step 3: Ingest Documents

**Sidebar → Document Ingestion:**

1. **PDF Documents:**
   - Click "Upload PDF files"
   - Select one or more PDF files
   - Examples: company policies, research papers, manuals

2. **Images (with OCR):**
   - Click "Upload images"
   - Select PNG/JPG/JPEG files
   - Requires Tesseract OCR for text extraction

3. **Web Articles:**
   - Enter URLs in the text area (one per line)
   - Examples:
     ```
     https://example.com/blog/remote-work-policy
     https://docs.company.com/benefits
     ```

4. Click **"📥 Ingest Documents"**

You'll see:
- Loading progress for each document
- Chunking statistics
- Total chunks stored in ChromaDB

### Step 4: Ask Questions with RAG

**Tab 1: "✅ Ask with RAG"**

1. Enter your question (e.g., "What is the company's remote work policy?")
2. Adjust "Retrieve k chunks" slider (default: 4)
3. Click **"🔍 Run RAG"**

The system will:
- Retrieve relevant chunks from your documents
- Show you the retrieved context (expandable)
- Generate an answer using Ollama with that context
- Display the answer with source citations

### Step 5: Compare Without RAG

**Tab 2: "❌ Ask without RAG (Comparison)"**

1. Enter the **same question** you asked with RAG
2. Click **"🚫 Run without RAG"**

The system will:
- Send the question directly to Ollama (no context)
- Show a generic or "I don't know" answer
- Demonstrate the value of RAG!

**Example Comparison:**

**Without RAG:**
> User: "How many days per week can employees work remotely?"
>
> Ollama: "I don't have information about your specific company's remote work policy. Please check with your HR department."

**With RAG:**
> User: "How many days per week can employees work remotely?"
>
> Ollama: "Based on the company policy document, employees can work remotely up to 3 days per week, subject to manager approval."

---

## Technical Details

### Embeddings

**Model:** `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions:** 384
- **Speed:** Fast (suitable for real-time retrieval)
- **Cost:** Free (runs locally)
- **Storage:** Model downloaded once, then cached

### Text Chunking

**Strategy:** RecursiveCharacterTextSplitter
- **Chunk Size:** 500 characters
- **Overlap:** 100 characters
- **Splitting Strategy:**
  1. Try splitting on `\n\n` (paragraphs)
  2. Then `\n` (lines)
  3. Then ` ` (words)
  4. Then characters
- **Benefits:** Maintains semantic coherence better than fixed-size chunking

### Vector Store

**Database:** ChromaDB
- **Storage:** Persistent (`./chroma_db/`)
- **Similarity:** Cosine distance
- **Retrieval:** Top-k similarity search (default k=4)
- **Cost:** Free (runs locally)

### LLM Integration

**Ollama via OpenAI-Compatible API:**

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="llama3",
    base_url="http://localhost:11434/v1",  # Ollama's OpenAI-compatible endpoint
    api_key="not-needed",  # Ollama doesn't require API key
    temperature=0  # Deterministic answers
)
```

**Why this works:**
- Ollama exposes an OpenAI-compatible API at `/v1/chat/completions`
- LangChain's `ChatOpenAI` can point to any OpenAI-compatible endpoint
- Just override `base_url` to point to Ollama

**Available Models:**
- `llama3` (recommended - fast and capable)
- `llama2` (older but still good)
- `mistral` (excellent for technical content)
- `phi` (lightweight)
- `gemma` (Google's model)

### Prompt Template

```
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say: "I don't know."

Context:
[1] (Source: document.pdf)
{chunk 1 content}

[2] (Source: webpage.html)
{chunk 2 content}

...

Question:
{user question}

Answer clearly and cite the source when possible:
```

---

## Tips for Different OSes

- Paths in this README use Unix-style separators (`/`). Python handles these fine on Windows too.
- Virtual environment activation differs:
  - macOS/Linux: `source venv/bin/activate`
  - Windows PowerShell: `.\venv\Scripts\Activate.ps1`
  - Windows cmd: `venv\Scripts\activate.bat`

---

## Troubleshooting

### Issue: "Cannot connect to Ollama"

**Solution:**
1. Check if Ollama is running:
   ```bash
   curl http://localhost:11434
   ```
   Should return: "Ollama is running"

2. If not running:
   ```bash
   ollama serve
   ```

3. Verify model is installed:
   ```bash
   ollama list
   ```

4. If model missing:
   ```bash
   ollama pull llama3
   ```

### Issue: "Model not found"

**Solution:**
Pull the model you selected in the UI:
```bash
ollama pull llama3
# or
ollama pull mistral
```

### Issue: "OCR not working for images"

**Solution:**
1. Install Tesseract OCR (see Installation section)
2. Install Python wrapper:
   ```bash
   pip install pytesseract
   ```
3. If still not working, images will use placeholder text

### Issue: "Slow embedding generation"

**Solution:**
- First run downloads the embedding model (~100MB)
- Subsequent runs use cached model (fast)
- If still slow, reduce chunk_size in `rag_pipeline.py`

### Issue: "ChromaDB errors"

**Solution:**
Delete the ChromaDB directory and reingest:
```bash
rm -rf chroma_db/
# Then re-run the app and ingest documents again
```

### Issue: "ModuleNotFoundError"

- Ensure you're in the project root directory.
- Make sure the virtual environment is activated.
- Re-run `pip install -r requirements.txt`.

---

## Performance Notes

**Embedding Generation:**
- First run: ~2-3 seconds per document (downloads model)
- Subsequent runs: <1 second per document (cached)

**LLM Response Time:**
- Depends on Ollama model and your hardware
- llama3: ~2-5 seconds on modern CPU
- Faster with GPU acceleration

**Vector Search:**
- Very fast (<100ms) for collections up to 10,000 chunks

---

## Extending the Project

Ideas if you come back to this:

- Add user authentication and multi-user support.
- Support more document types (e.g. DOCX, HTML) in `load_documents.py`.
- Add metadata filtering (by filename, date, tags) in `rag_pipeline.py`.
- Persist conversation history or add logging.
- Deploy behind a reverse proxy for team access while keeping data local.

---

## Credits

Built using:
- [LangChain](https://www.langchain.com/) - RAG framework
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [sentence-transformers](https://www.sbert.net/) - Embeddings
- [Streamlit](https://streamlit.io/) - Web interface

---

**Ready to build your RAG system? Start with the Installation section above!** 🚀
