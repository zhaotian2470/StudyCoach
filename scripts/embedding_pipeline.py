"""从 PDF 提取章节、生成向量，并写入 embedding_books。

运行示例：./.venv/bin/python scripts/embedding_pipeline.py
"""

import os
import sys
from pathlib import Path

from infrastructure.rag.document_chunker import chunk_chapter_documents
from infrastructure.rag.pdf_extractor import extract_chapter_documents
from infrastructure.rag.raptor_index import build_raptor_index
from tools.tools_env import load_env
from tools.tools_model import create_chat_model, create_embedding_model
from infrastructure.pg.table_embedding_books import save_embedding_books

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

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
        pdf=PROJECT_ROOT / "resources/books/DreamofTheRedChamber.pdf",
        last_page=1313,
        limit=0,
    )
