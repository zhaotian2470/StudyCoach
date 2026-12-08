"""文学作品知识库检索工具。"""

import os
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool
from sqlalchemy import create_engine

from infrastructure.rag.bm25_index import BM25Index
from infrastructure.rag.chunker.common_chunker import CommonChunker
from infrastructure.rag.chunker.constants import NUMBERED_NOTE_HEADER_PATTERN
from infrastructure.rag.hybrid_retriever import hybrid_search
from infrastructure.rag.extractor.pdf_extractor import PDFExtractor
from utils.model import create_embedding_model


_BOOKS_DIR = Path(__file__).resolve().parents[1] / "resources/books"
_LAST_PAGE_BY_NAME = {"DreamofTheRedChamber.pdf": 1313}
_TITLE_BY_NAME = {"DreamofTheRedChamber.pdf": "红楼梦"}


@lru_cache(maxsize=1)
def _retrieval_dependencies():
    """首次检索时加载依赖，并复用索引、模型和数据库连接池。"""
    connection_string = os.getenv("PGVECTOR_CONNECTION_STRING", "").strip()
    if not connection_string:
        raise ValueError("PGVECTOR_CONNECTION_STRING 不能为空")

    chapters = [
        chapter
        for pdf_path in sorted(_BOOKS_DIR.glob("*.pdf"))
        for chapter in PDFExtractor(
            pdf_path, last_page=_LAST_PAGE_BY_NAME.get(pdf_path.name)
        ).extract()
    ]
    index = BM25Index(
        CommonChunker(chapters, note_header=NUMBERED_NOTE_HEADER_PATTERN).chunk()
    )
    embedding_model = create_embedding_model()
    embedding_model.check_embedding_ctx_length = False
    engine = create_engine(connection_string)
    return index, embedding_model, engine


@tool
def search_literature(query: str) -> str:
    """检索文学作品原文及摘要，用于回答人物、情节、章节等相关问题。"""
    """需要提前加载环境变量"""
    query = query.strip()
    if not query:
        return "检索问题不能为空。"

    index, embedding_model, engine = _retrieval_dependencies()
    documents = hybrid_search(query, index, embedding_model, engine)

    passages = []
    for document in documents:
        metadata = document.metadata
        source_name = Path(str(metadata.get("source", ""))).name
        book_title = _TITLE_BY_NAME.get(
            source_name, Path(source_name).stem or "未知作品"
        )

        chapter_number = metadata.get("chapter_number")
        chapter_numbers = metadata.get("chapter_numbers") or []
        if chapter_number:
            location = f"《{book_title}》·第{chapter_number}回"
        elif chapter_numbers:
            listed = "、".join(str(number) for number in chapter_numbers[:6])
            suffix = "等" if len(chapter_numbers) > 6 else ""
            location = f"《{book_title}》·涉及第{listed}{suffix}回"
        else:
            location = f"《{book_title}》·章节未标注"

        title = metadata.get("chapter_title")
        if title and title != "跨章节摘要":
            location += f"·{title}"
        if metadata.get("content_type") == "summary":
            location += "（摘要）"

        passages.append(
            f"[{len(passages) + 1}] {location}\n{document.page_content.strip()}"
        )

    return "\n\n".join(passages) if passages else "未找到相关文学资料。"
