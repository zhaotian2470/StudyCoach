"""从文档提取章节、生成向量，并写入 embedding_books。

运行示例：./.venv/bin/python scripts/embedding_pipeline.py
"""

import os
import sys
from pathlib import Path

from infrastructure.rag.book_info.book_catalog import BookSpec, JOURNEY_TO_THE_WEST
from infrastructure.rag.chunker.factory import create_chunker
from infrastructure.rag.extractor.factory import create_extractor
from infrastructure.rag.raptor_index import build_raptor_index
from utils.env import load_env
from utils.model import create_chat_model, create_embedding_model
from infrastructure.pg.table_embedding_books import save_embedding_books

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def run_embedding_pipeline(book: BookSpec, limit: int | None = None) -> None:
    """从文档提取章节、生成分片向量并写入数据库。

    Args:
        book: 要处理的作品配置。
        limit: 处理的分片数量上限。None 表示不限制；
            负数会抛出 ValueError。提取和切分会在应用限制前完成。
    """
    if limit is not None and limit < 0:
        raise ValueError("limit 不能为负数")

    connection = os.getenv("PGVECTOR_CONNECTION_STRING", "").strip()
    if not connection:
        raise ValueError("PGVECTOR_CONNECTION_STRING 不能为空")

    chapters = create_extractor(book).extract()
    chunks = create_chunker(book, chapters).chunk()
    if limit is not None:
        chunks = chunks[:limit]
    if not chunks:
        raise ValueError("文档未生成任何分片")

    embedding = create_embedding_model()
    embedding.check_embedding_ctx_length = False
    embedding.chunk_size = 20
    nodes, vectors = build_raptor_index(chunks, embedding, create_chat_model())
    saved_ids = save_embedding_books(
        nodes, vectors, connection, replace_source=chunks[0].metadata["source"]
    )
    print(
        f"已从 {len(chapters)} 个章节、{len(chunks)} 个原始分片中"
        f"生成并写入 {len(saved_ids)} 个 RAPTOR 节点。"
    )
    for saved_id in saved_ids:
        print(saved_id)


if __name__ == "__main__":
    load_env()
    run_embedding_pipeline(
        book=JOURNEY_TO_THE_WEST,
        limit=None,
    )
