"""文学作品知识库检索工具。"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from langchain_core.tools import tool
from pydantic import Field
from sqlalchemy import create_engine

from infrastructure.rag.bm25_index import BM25Index
from infrastructure.rag.book_info.book_catalog import (
    BOOKS_BY_FILENAME,
    get_all_books,
    get_book_by_title,
)
from infrastructure.rag.chunker.factory import create_chunker
from infrastructure.rag.hybrid_retriever import hybrid_search
from infrastructure.rag.extractor.factory import create_extractor
from utils.model import create_embedding_model


_BOOK_TITLES = "、".join(book.title for book in get_all_books())


@lru_cache(maxsize=1)
def _retrieval_dependencies():
    """首次检索时加载依赖，并复用索引、模型和数据库连接池。"""
    connection_string = os.getenv("PGVECTOR_CONNECTION_STRING", "").strip()
    if not connection_string:
        raise ValueError("PGVECTOR_CONNECTION_STRING 不能为空")

    chunks = []
    for book in get_all_books():
        chapters = create_extractor(book).extract()
        chunks.extend(create_chunker(book, chapters).chunk())
    index = BM25Index(chunks)
    embedding_model = create_embedding_model()
    embedding_model.check_embedding_ctx_length = False
    engine = create_engine(connection_string)
    return index, embedding_model, engine


@tool
def search_literature(
    query: Annotated[
        str,
        Field(description="要检索的具体问题或关键词，保留人物、情节、章节等关键线索。"),
    ],
    book_title: Annotated[
        str,
        Field(
            description=(
                "指定检索的作品书名，只能填写书目中的准确书名："
                f"{_BOOK_TITLES}。"
                "不要添加书名号，也不要填写别名、文件名、人物名或章节名；"
                "涉及多部作品时，请分别调用本工具。"
            )
        ),
    ],
) -> str:
    """仅当书目中的某部作品有助于回答用户问题时，才调用本工具检索该作品的原文及摘要。
    将相关作品的准确书名填入 book_title；不要检索无关作品。
    如果书目中的作品均无助于回答，则不要调用本工具。
    """
    """需要提前加载环境变量"""
    query = query.strip()
    if not query:
        return "检索问题不能为空。"

    book_title = book_title.strip()
    if not book_title:
        return "书名不能为空。"
    try:
        selected_book = get_book_by_title(book_title)
    except ValueError as exc:
        return f"{exc}。可选书名：{_BOOK_TITLES}。"

    index, embedding_model, engine = _retrieval_dependencies()
    documents = hybrid_search(
        query, index, embedding_model, engine,
        source=str(selected_book.relative_path),
    )

    passages = []
    for document in documents:
        metadata = document.metadata
        source_name = Path(str(metadata.get("source", ""))).name
        book = BOOKS_BY_FILENAME.get(source_name)
        book_title = book.title if book else Path(source_name).stem or "未知作品"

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
