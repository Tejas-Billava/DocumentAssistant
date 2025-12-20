from pathlib import Path
from typing import Optional

import shutil
from backend.utils.text_splitter import build_text_splitter
from backend.utils.prompting import build_guarded_chain, NOT_FOUND_MESSAGE

from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

class RAGService:
    """Service layer handling ingestion, retrieval, and guarded answering."""

    def __init__(
        self,
        persist_directory: Path,
        llm_model: str = "gemma3",
        embedding_model: str = "BAAI/bge-small-en-v1.5",
        chunk_size: int = 500,
        chunk_overlap: int = 100,
        top_k: int = 4,
        similarity_threshold: float = 0.35,
    ) -> None:
        self.persist_directory = persist_directory
        self.llm_model = llm_model
        self.embedding_model_name = embedding_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

        self._embedding_fn = HuggingFaceEmbeddings(model_name=self.embedding_model_name)
        self.vector_store: Optional[Chroma] = None
        self._chain = build_guarded_chain(self.llm_model)

    def reset_store(self) -> None:
        """Remove existing persisted vectors."""
        if self.persist_directory.exists():
            shutil.rmtree(self.persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.vector_store = None

    def ingest_pdf(self, pdf_path: Path) -> None:
        """Load, chunk, embed, and persist vectors for a PDF."""
        self.reset_store()
        loader = PyPDFLoader(str(pdf_path))
        documents = loader.load()
        splitter = build_text_splitter(self.chunk_size, self.chunk_overlap)
        chunks = splitter.split_documents(documents)
        self.vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=self._embedding_fn,
            persist_directory=str(self.persist_directory),
            collection_metadata={"hnsw:space": "cosine"},
        )

    def _retrieve_with_scores(self, query: str):
        if not self.vector_store:
            return []
        return self.vector_store.similarity_search_with_score(query, k=self.top_k)

    def answer(self, question: str) -> str:
        """Retrieve relevant context and generate an answer with guardrails."""
        results = self._retrieve_with_scores(question)
        # print(f"results: {results}")
        if not results:
            return NOT_FOUND_MESSAGE

        scored = []
        for doc, distance in results:
            similarity = 1 - distance  # cosine distance to similarity
            scored.append((doc, similarity))

        # print(f"scored: {scored}")

        top_similarity = max(sim for _, sim in scored) if scored else 0.0
        if top_similarity < self.similarity_threshold:
            return NOT_FOUND_MESSAGE

        # print(f"top_similarity: {top_similarity}")

        context = "\n\n".join(doc.page_content for doc, _ in scored)
        if not context.strip():
            return NOT_FOUND_MESSAGE

        # print(f"context: {context}")

        raw_response = self._chain.invoke({"context": context, "question": question}).strip()

        # print(f"raw_response: {raw_response}")
        normalized = raw_response.strip()

        # print(f"normalized: {normalized}")
        if normalized.lower() == NOT_FOUND_MESSAGE.lower():
            return NOT_FOUND_MESSAGE
        if top_similarity < self.similarity_threshold or not normalized:
            return NOT_FOUND_MESSAGE
        return normalized
