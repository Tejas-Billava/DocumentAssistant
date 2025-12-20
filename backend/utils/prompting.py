from typing import Callable

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama


NOT_FOUND_MESSAGE = "I cannot find the answer to that question in the provided document."


def build_guarded_chain(llm_model: str) -> Callable:
    """Build a grounded but responsive RAG generation chain."""
    
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                f"""
You are a helpful document-based assistant.

Guidelines:
- Answer questions using ONLY the information in the provided context.
- If the answer is clearly stated or can be directly inferred from the context, provide a concise answer.
- If the context does not contain the answer, respond exactly with:
{NOT_FOUND_MESSAGE}
- Do not use outside knowledge.
- Keep answers short and factual.
""".strip(),
            ),
            (
                "human",
                """
Context:
{context}

Question:
{question}

Answer based only on the context above.
""".strip(),
            ),
        ]
    )

    chain = prompt | ChatOllama(model=llm_model, temperature=0) | StrOutputParser()
    return chain
