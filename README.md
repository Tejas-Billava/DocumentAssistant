# Local Document Q&A Assistant (RAG, Ollama, Streamlit)

## 1. Project Overview
A fully local Retrieval-Augmented Generation (RAG) assistant that:
- Ingests PDF documents
- Chunks and embeds content locally (no paid APIs)
- Stores embeddings on disk with ChromaDB
- Answers user questions strictly from the document context using an Ollama-hosted LLM
- Refuses to answer when the information is not in the document

## 2. Prerequisites
- Python 3.9+
- Ollama installed and running locally
- Pull the model:
  ```bash
  ollama pull gemma3
  ```

## 3. Installation

### Windows
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Linux / Mac
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 4. Usage

### Frontend
```bash
cd frontend
streamlit run main.py
```

### Backend
```bash
uvicorn backend.main:app --reload
```



## 5. Architecture Decisions
- **Chunk size = 500 tokens**: balances semantic coherence with retrieval granularity; large enough to keep context meaningful, small enough to avoid dilution.
- **Chunk overlap = 100 tokens**: preserves context continuity across chunks to avoid boundary loss.
- **Vector DB = ChromaDB**: lightweight, local, supports persistent disk storage, and integrates cleanly with LangChain.
- **Embeddings = BAAI/bge-small-en-v1.5**: an open-source Hugging Face embedding model selected for efficient, fully local semantic search with low computational overhead.
- **Retrieval = top_k=4 with similarity threshold (0.35)**: returns the most relevant passages while guarding against weak matches.
- **Guardrail**: If no confident match or empty context, the system responds exactly:  
  `I cannot find the answer to that question in the provided document.`



## 6. System Architecture

![System Architecture](SystemArchitecture.png)

### Architecture Overview

The system follows a client-server architecture with the following key components:

1. **Frontend (Streamlit)**
   - User interface for document upload and Q&A interaction
   - Communicates with backend via REST API

2. **Backend (FastAPI)**
   - Handles document processing and question answering
   - Implements RAG pipeline with local models
   - Manages vector store operations

3. **Core Components**
   - Document Processor: Extracts and chunks text from PDFs
   - Embedding Model: BAAI/bge-small-en-v1.5 for semantic search
   - Vector Store: ChromaDB for efficient similarity search
   - LLM: Gemma 3 via Ollama for response generation

4. **Data Flow**
   - PDF → Document Processor → Text Chunks → Embeddings → Vector Store
   - Question → Embeddings → Similarity Search → Context + Question → LLM → Answer


## 6. Limitations & Future Improvements
- Single-document session; re-upload replaces the store.
- Future: multi-document indexing, richer UI (source snippets), model selection UI, adjustable thresholds.


