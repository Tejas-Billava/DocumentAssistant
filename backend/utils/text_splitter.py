from typing import Callable

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter


def build_text_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    """Create a token-aware splitter for PDF text."""
    encoding = tiktoken.get_encoding("cl100k_base")
    length_fn: Callable[[str], int] = lambda text: len(encoding.encode(text))

    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
        length_function=length_fn,
    )
