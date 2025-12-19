from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, HTTPException, UploadFile

from backend.models.schemas import AskResponse, QuestionRequest, UploadResponse
from backend.services.rag_service import RAGService
from backend.utils.file_io import save_bytes_to_temp
from backend.utils.prompting import NOT_FOUND_MESSAGE


router = APIRouter(prefix="/rag", tags=["rag"])

# Simple in-memory store for the current PDF/session
_service: Optional[RAGService] = None
_last_pdf_name: Optional[str] = None

# Defaults consistent with Streamlit client
PERSIST_DIR = Path("data/chroma")
LLM_MODEL = "gemma3"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 4
SIM_THRESHOLD = 0.35


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> UploadResponse:
    """Upload and index a PDF."""
    global _service, _last_pdf_name

    if file.content_type not in {"application/pdf", "application/octet-stream"}:
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file.")

    pdf_path = save_bytes_to_temp(content, suffix=".pdf")
    service = RAGService(
        persist_directory=PERSIST_DIR,
        llm_model=LLM_MODEL,
        embedding_model=EMBED_MODEL,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        top_k=TOP_K,
        similarity_threshold=SIM_THRESHOLD,
    )
    service.ingest_pdf(pdf_path)
    _service = service
    _last_pdf_name = file.filename
    return UploadResponse(status="ok", message="PDF ingested", file_name=file.filename)


@router.post("/ask")
async def ask_question(payload: QuestionRequest) -> AskResponse:
    """Answer a question using the uploaded PDF context."""
    if _service is None:
        raise HTTPException(status_code=400, detail="No PDF uploaded yet.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    answer = _service.answer(question) or NOT_FOUND_MESSAGE
    return AskResponse(answer=answer, file_name=_last_pdf_name)
