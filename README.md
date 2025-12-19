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
  ollama pull mistral
  ```

## 3. Installation
```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

## 4. Usage
```bash
streamlit run main.py
```

## 5. Architecture Decisions
- **Chunk size = 500 tokens**: balances semantic coherence with retrieval granularity; large enough to keep context meaningful, small enough to avoid dilution.
- **Chunk overlap = 100 tokens**: preserves context continuity across chunks to avoid boundary loss.
- **Vector DB = ChromaDB**: lightweight, local, supports persistent disk storage, and integrates cleanly with LangChain.
- **Embeddings = sentence-transformers/all-MiniLM-L6-v2**: small, fast, and fully local for quick startup and low resource use.
- **Retrieval = top_k=4 with similarity threshold (0.35)**: returns the most relevant passages while guarding against weak matches.
- **Guardrail**: If no confident match or empty context, the system responds exactly:  
  `I cannot find the answer to that question in the provided document.`

## 6. Limitations & Future Improvements
- Single-document session; re-upload replaces the store.
- Answers are concise; no citations are shown.
- Future: multi-document indexing, richer UI (source snippets), model selection UI, adjustable thresholds.
