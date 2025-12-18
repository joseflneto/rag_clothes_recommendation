from __future__ import annotations

import yaml
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from langchain_core.documents import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from tqdm import tqdm
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def chunked(iterable, n: int):
    batch = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch

def safe_col(c):
    return F.coalesce(F.col(c).cast("string"), F.lit(""))

def main(cfg_path: str = "config.yaml"):
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    csv_path = cfg["paths"]["articles_csv"]
    collection_name = cfg["chroma"]["collection_name"]
    persist_directory = cfg["chroma"]["persist_directory"]
    model_name = cfg["embeddings"]["model_name"]
    device = cfg["embeddings"].get("device", "cpu")
    batch_size = int(cfg["indexing"].get("batch_size", 256))

    logger.info("Initializing spark session")
    spark = (
        SparkSession.builder
        .appName("HM Chroma Indexer")
        .getOrCreate()
    )

    logger.info("Loading dataframe")
    df = spark.read.csv(csv_path, header=True, inferSchema=True)

    logger.info("Preprocessing data")
    df = df.withColumn(
        "doc_text",
        F.concat_ws(
            "\n",
            F.concat(F.lit("Name: "), safe_col("prod_name")),
            F.concat(F.lit("Type: "), safe_col("product_type_name")),
            F.concat(F.lit("Group: "), safe_col("product_group_name")),
            F.concat(F.lit("Index group: "), safe_col("index_group_name")),
            F.concat(F.lit("Section: "), safe_col("section_name")),
            F.concat(F.lit("Color: "), safe_col("colour_group_name")),
            F.concat(F.lit("Color value: "), safe_col("perceived_colour_value_name")),
            F.concat(F.lit("Description: "), safe_col("detail_desc")),
        )
    )


    df = df.select(
        F.col("article_id").cast("string").alias("article_id"),
        F.col("doc_text"),
        F.col("product_type_name").cast("string").alias("product_type_name"),
        F.col("product_group_name").cast("string").alias("product_group_name"),
        F.col("index_group_name").cast("string").alias("index_group_name"),
        F.col("section_name").cast("string").alias("section_name"),
        F.col("colour_group_name").cast("string").alias("colour_group_name"),
        F.col("perceived_colour_value_name").cast("string").alias("perceived_colour_value_name"),
        F.col("prod_name").cast("string").alias("prod_name"),
    ).where(F.col("article_id").isNotNull())

    

    logger.info("Setting embeddings")
    
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": device},
        encode_kwargs={"normalize_embeddings": True},
    )

    logger.info("Setting embeddings")
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_directory,
    )
    
    logger.info("Filling database")

    it = df.select(
        "article_id",
        "doc_text",
        "prod_name",
        "product_type_name",
        "product_group_name",
        "index_group_name",
        "section_name",
        "colour_group_name",
        "perceived_colour_value_name",
    ).toLocalIterator()

    total = 0
    total_rows = df.count()
    total_batches = (total_rows + batch_size - 1) // batch_size

    for rows in tqdm(chunked(it, batch_size), total=total_batches):
        texts = []
        metadatas = []
        ids = []

        for r in rows:
            ids.append(str(r["article_id"]))         
            texts.append(r["doc_text"])
            metadatas.append({
                "article_id": str(r["article_id"]),
                "prod_name": r["prod_name"] or "",
                "product_type_name": r["product_type_name"] or "",
                "product_group_name": r["product_group_name"] or "",
                "index_group_name": r["index_group_name"] or "",
                "section_name": r["section_name"] or "",
                "colour_group_name": r["colour_group_name"] or "",
                "perceived_colour_value_name": r["perceived_colour_value_name"] or "",
            })

        vector_store.add_texts(texts=texts, metadatas=metadatas, ids=ids)
        total += len(texts)

    spark.stop()
    logger.info(f"Done. Indexed {total} docs")


if __name__ == "__main__":
    main()
