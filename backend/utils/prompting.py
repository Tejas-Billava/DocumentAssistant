from typing import Callable

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


NOT_FOUND_MESSAGE = "I cannot find the answer to that question in the provided document."


def build_guarded_chain(llm_model: str) -> Callable:
    """Build a guarded generation chain that refuses to answer outside context."""
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a strict assistant that answers only using the provided document context. "
                f"If the answer is missing from the context, respond exactly with:\n{NOT_FOUND_MESSAGE}",
            ),
            (
                "human",
                "Context:\n{context}\n\nQuestion: {question}\n\nAnswer in a concise sentence, using only the context.",
            ),
        ]
    )
    chain = prompt | ChatOllama(model=llm_model, temperature=0) | StrOutputParser()
    return chain
