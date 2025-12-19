from pathlib import Path
from typing import Optional

from pydantic import BaseModel, Field


class UploadResponse(BaseModel):
    status: str = Field(..., example="ok")
    message: str = Field(..., example="PDF ingested")
    file_name: Optional[str] = Field(None, example="document.pdf")


class AskResponse(BaseModel):
    answer: str = Field(..., example="The policy expires on December 31, 2025.")
    file_name: Optional[str] = Field(None, example="document.pdf")


class QuestionRequest(BaseModel):
    question: str = Field(..., min_length=1, example="What is the warranty period?")
