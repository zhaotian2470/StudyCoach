"""融合 BM25 和 embedding_books 的检索结果。"""

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.engine import Engine

from infrastructure.rag.bm25_index import BM25Index
from infrastructure.pg.table_embedding_books import (
    EMBEDDING_DIMENSION,
    generate_embedding_books_id,
)


def hybrid_search(
    query: str,
    bm25_index: BM25Index,
    embedding_model: Embeddings,
    engine: Engine,
    k: int = 6,
    *,
    source: str | None = None,
) -> list[Document]:
    """两路各召回k条记录，按 RRF 分数融合并返回。"""
    if k <= 0:
        raise ValueError("k 必须大于 0")
    if source is not None and not source.strip():
        raise ValueError("source 不能为空")
    if not query.strip():
        return []

    bm25_results = bm25_index.search(query, k, source=source)

    query_vector = embedding_model.embed_query(query)
    if len(query_vector) != EMBEDDING_DIMENSION:
        raise ValueError("查询向量维度必须为 1024")

    statement = text("""
        SELECT id, document, metadata
        FROM embedding_books
        WHERE (CAST(:source AS TEXT) IS NULL OR metadata->>'source' = :source)
        ORDER BY embedding <=> :query_embedding
        LIMIT :k
    """).bindparams(bindparam("query_embedding", type_=Vector(EMBEDDING_DIMENSION)))
    with engine.connect() as connection:
        vector_results = connection.execute(
            statement, {"query_embedding": query_vector, "k": k, "source": source}
        ).mappings().all()

    documents: dict[str, Document] = {}
    scores: dict[str, float] = {}
    seen_bm25: set[str] = set()
    for rank, document in enumerate(bm25_results, start=1):
        chunk_id = generate_embedding_books_id(document)
        if chunk_id in seen_bm25:
            continue
        seen_bm25.add(chunk_id)
        documents[chunk_id] = document
        scores[chunk_id] = 1 / (60 + rank)

    for rank, row in enumerate(vector_results, start=1):
        chunk_id = str(row["id"])
        documents.setdefault(
            chunk_id,
            Document(page_content=row["document"], metadata=row["metadata"]),
        )
        scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (60 + rank)

    ranked_ids = sorted(scores, key=lambda chunk_id: -scores[chunk_id])
    return [documents[chunk_id] for chunk_id in ranked_ids[:2*k]]


if __name__ == "__main__":
    import os

    from infrastructure.rag.book_info.book_catalog import (
        DREAM_OF_THE_RED_CHAMBER,
        get_all_books,
    )
    from infrastructure.rag.chunker.factory import create_chunker
    from infrastructure.rag.extractor.factory import create_extractor
    from utils.env import load_env
    from utils.model import create_embedding_model

    load_env()
    connection_string = os.getenv("PGVECTOR_CONNECTION_STRING", "").strip()
    if not connection_string:
        raise ValueError("PGVECTOR_CONNECTION_STRING 不能为空")

    chunks = []
    for book in get_all_books():
        chapters = create_extractor(book).extract()
        chunks.extend(create_chunker(book, chapters).chunk())
    bm25_index = BM25Index(chunks)

    embedding_model = create_embedding_model()
    embedding_model.check_embedding_ctx_length = False
    engine = create_engine(connection_string)
    try:
        cases = (
            ("贾宝玉的前身，是石头吗", {
                "source": str(DREAM_OF_THE_RED_CHAMBER.path.resolve())
            }),
            ("孙悟空大闹天宫", {}),
        )
        for query, search_kwargs in cases:
            results = hybrid_search(
                query, bm25_index, embedding_model, engine, **search_kwargs
            )
            print(f"查询：{query}，命中：{len(results)}")
            for index, document in enumerate(results, start=1):
                print(f"\n{index}. {document.metadata}\n{document.page_content}")
    finally:
        engine.dispose()
