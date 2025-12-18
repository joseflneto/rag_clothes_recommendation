import yaml
from pathlib import Path

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


CONFIG_PATH = "config.yaml"


def main():
    # Load config
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    chroma_cfg = cfg["chroma"]
    emb_cfg = cfg["embeddings"]

    logger.info("Creating chroma vector store")

    # Embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name=emb_cfg["model_name"],
        model_kwargs={"device": emb_cfg.get("device", "cpu")},
        encode_kwargs={"normalize_embeddings": True},
    )

    # Vector store (no indexing yet)
    vector_store = Chroma(
        collection_name=chroma_cfg["collection_name"],
        embedding_function=embeddings,
        persist_directory=chroma_cfg["persist_directory"],
    )

    logger.info("Chroma vector store created")
    logger.info(f"Collection: {chroma_cfg['collection_name']}")
    logger.info("Persist dir: {Path(chroma_cfg['persist_directory']).resolve()}")


if __name__ == "__main__":
    main()