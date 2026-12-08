from collections.abc import Sequence
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB

EMBEDDING_DIMENSION = 1024


def generate_embedding_books_id(document: Document) -> str:
    """按分片来源、章节、序号和正文生成稳定 ID。"""
    key = "|".join((
        str(document.metadata["source"]),
        str(document.metadata["chapter_number"]),
        str(document.metadata["chunk_index"]),
        document.page_content,
    ))
    return str(uuid5(NAMESPACE_URL, key))


def save_embedding_books(
    chunks: Sequence[Document],
    vectors: Sequence[Sequence[float]],
    connection_string: str,
    *,
    replace_source: str | None = None,
) -> list[str]:
    """将分片和对应向量写入 embedding_books。"""
    if len(chunks) != len(vectors):
        raise ValueError("向量数量与分片数量不一致")
    if any(len(vector) != EMBEDDING_DIMENSION for vector in vectors):
        raise ValueError("向量维度必须为 1024")
    if replace_source is not None and (
        not replace_source
        or any(chunk.metadata.get("source") != replace_source for chunk in chunks)
    ):
        raise ValueError("替换索引时，所有节点必须属于同一来源")
    if not chunks:
        return []

    rows = []
    for chunk, vector in zip(chunks, vectors):
        rows.append({
            "id": generate_embedding_books_id(chunk),
            "document": chunk.page_content,
            "embedding": list(vector),
            "metadata": dict(chunk.metadata),
        })

    engine = create_engine(connection_string)
    try:
        with engine.begin() as connection:
            if replace_source is not None:
                connection.execute(
                    text("DELETE FROM embedding_books WHERE metadata->>'source' = :source"),
                    {"source": replace_source},
                )
            statement = text("""
                INSERT INTO embedding_books (id, document, embedding, metadata)
                VALUES (:id, :document, :embedding, :metadata)
                ON CONFLICT (id) DO UPDATE SET
                    document = EXCLUDED.document,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
            """).bindparams(
                bindparam("embedding", type_=Vector(EMBEDDING_DIMENSION)),
                bindparam("metadata", type_=JSONB),
            )
            connection.execute(statement, rows)
    finally:
        engine.dispose()
    return [row["id"] for row in rows]
