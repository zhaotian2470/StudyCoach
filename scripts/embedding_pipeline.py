"""从 PDF 提取章节、生成向量，并写入 embedding_books。

运行示例：./.venv/bin/python scripts/embedding_pipeline.py
"""

import os
import sys
from collections.abc import Sequence
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, create_engine, text
from sqlalchemy.dialects.postgresql import JSONB

from infrastructure.rag.chunk_embedder import embed_chunks
from infrastructure.rag.document_chunker import chunk_chapter_documents
from infrastructure.rag.pdf_extractor import extract_chapter_documents
from tools.tools_env import load_env
from tools.tools_model import create_embedding_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def save_book_embeddings(
    chunks: Sequence[Document],
    vectors: Sequence[Sequence[float]],
    connection_string: str,
) -> list[str]:
    """将分片和对应向量写入 embedding_books。"""
    if len(chunks) != len(vectors):
        raise ValueError("向量数量与分片数量不一致")
    if any(len(vector) != 1024 for vector in vectors):
        raise ValueError("向量维度必须为 1024")
    if not chunks:
        return []

    rows = []
    for chunk, vector in zip(chunks, vectors):
        key = "|".join((
            str(chunk.metadata["source"]),
            str(chunk.metadata["chapter_number"]),
            str(chunk.metadata["chunk_index"]),
            chunk.page_content,
        ))
        rows.append({
            "id": str(uuid5(NAMESPACE_URL, key)),
            "document": chunk.page_content,
            "embedding": list(vector),
            "metadata": dict(chunk.metadata),
        })

    engine = create_engine(connection_string)
    try:
        with engine.begin() as connection:
            statement = text("""
                INSERT INTO embedding_books (id, document, embedding, metadata)
                VALUES (:id, :document, :embedding, :metadata)
                ON CONFLICT (id) DO UPDATE SET
                    document = EXCLUDED.document,
                    embedding = EXCLUDED.embedding,
                    metadata = EXCLUDED.metadata
            """).bindparams(
                bindparam("embedding", type_=Vector(1024)),
                bindparam("metadata", type_=JSONB),
            )
            connection.execute(statement, rows)
    finally:
        engine.dispose()
    return [row["id"] for row in rows]


def run_embedding_pipeline(pdf: Path, last_page: int, limit: int) -> None:
    """从 PDF 提取章节、生成分片向量并写入数据库。

    Args:
        pdf: 要处理的 PDF 路径。
        last_page: 最后一页正文的页码。
        limit: 处理的分片数量上限。0 表示处理全部分片；正数仅处理
            前 limit 个分片；负数会抛出 ValueError。PDF 提取和切分
            会在应用此限制前完成。
    """
    if limit < 0:
        raise ValueError("limit 不能为负数")

    connection = os.getenv("PGVECTOR_CONNECTION_STRING", "").strip()
    if not connection:
        raise ValueError("PGVECTOR_CONNECTION_STRING 不能为空")

    chapters = extract_chapter_documents(pdf, last_page=last_page)
    chunks = chunk_chapter_documents(chapters)
    if limit:
        chunks = chunks[:limit]
    if not chunks:
        raise ValueError("PDF 未生成任何分片")

    embedding = create_embedding_model()
    embedding.check_embedding_ctx_length = False
    embedding.chunk_size = 20
    vectors = embed_chunks(chunks, embedding)
    saved_ids = save_book_embeddings(chunks, vectors, connection)
    print(f"已从 {len(chapters)} 个章节中生成并写入 {len(saved_ids)} 个分片。")
    for saved_id in saved_ids:
        print(saved_id)


if __name__ == "__main__":
    load_env()
    run_embedding_pipeline(
        pdf=PROJECT_ROOT / "resources/books/DreamofTheRedChamber.pdf",
        last_page=1313,
        limit=0,
    )
