from __future__ import annotations

import yaml
from typing import List

from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI
from langchain_community.embeddings import HuggingFaceEmbeddings

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# ---------- Utilities ----------

def load_config(path: str = "config.yaml") -> dict:
    """Load YAML configuration from disk."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_docs(docs: List[Document]) -> str:
    """
    Format retrieved documents into a readable context for classic QA.
    Here: 1 product = 1 document (no chunking).
    """
    blocks = []
    for i, doc in enumerate(docs, 1):
        md = doc.metadata or {}
        header = (
            f"[Product {i}]\n"
            f"article_id: {md.get('article_id', '')}\n"
            f"name: {md.get('prod_name', '')}\n"
            f"type: {md.get('product_type_name', '')}\n"
            f"section: {md.get('section_name', '')}"
        )
        blocks.append(header + "\n" + (doc.page_content or "").strip())

    return "\n\n".join(blocks)


# ---------- Builders ----------

def build_vector_store(cfg: dict) -> Chroma:
    """Open (or create if missing) a persisted Chroma collection."""
    embeddings = HuggingFaceEmbeddings(
        model_name=cfg["embeddings"]["model_name"],
        model_kwargs={"device": cfg["embeddings"].get("device", "cpu")},
        encode_kwargs={"normalize_embeddings": True},
    )

    return Chroma(
        collection_name=cfg["chroma"]["collection_name"],
        persist_directory=cfg["chroma"]["persist_directory"],
        embedding_function=embeddings,
    )


def build_llm(cfg: dict) -> ChatOpenAI:
    """Create an OpenAI-compatible chat client pointing to DeepSeek."""
    llm_cfg = cfg["llm"]

    if not llm_cfg.get("api_key"):
        raise RuntimeError("DeepSeek API key is missing in config.yaml (llm.api_key).")

    return ChatOpenAI(
        base_url=llm_cfg["base_url"],
        api_key=llm_cfg["api_key"],
        model=llm_cfg["model"],
        temperature=float(llm_cfg.get("temperature", 0.2)),
        max_tokens=int(llm_cfg.get("max_tokens", 600)),
    )


# ---------- App ----------

def main(cfg_path: str = "config.yaml") -> None:
    cfg = load_config(cfg_path)

    vector_store = build_vector_store(cfg)
    retriever = vector_store.as_retriever(
        search_kwargs={"k": int(cfg["retrieval"].get("k", 6))}
    )

    llm = build_llm(cfg)

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a product recommendation assistant.\n"
                "Use ONLY the information in the provided context.\n"
                "If the context is insufficient, say so explicitly.\n\n"
                "Your response must include:\n"
                "1) A short direct answer\n"
                "2) A ranked list of up to 5 products (article_id + name + 1-line reason)\n"
                "3) A brief explanation of why these products match the request",
            ),
            ("user", "Question:\n{question}\n\nContext:\n{context}"),
        ]
    )

    # RAG pipeline: question -> retrieve docs -> format context -> prompt -> LLM -> text
    rag_chain = (
        {
            "question": RunnablePassthrough(),
            "context": retriever | RunnableLambda(format_docs),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    print("RAG is ready. Type a question (press enter to exit).")

    while True:
        question = input("\n> ").strip()
        if not question:
            break

        answer = rag_chain.invoke(question)
        print("\n" + answer)


if __name__ == "__main__":
    main()
