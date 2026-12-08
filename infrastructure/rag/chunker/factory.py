from collections.abc import Sequence

from langchain_core.documents import Document

from infrastructure.rag.book_info.book_catalog import BookSpec
from infrastructure.rag.chunker.common_chunker import CommonChunker


def create_chunker(
    book: BookSpec, chapters: Sequence[Document]
) -> CommonChunker:
    return CommonChunker(book, chapters)
