from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document

from infrastructure.rag.chunker.common_chunker import CommonChunker
from infrastructure.rag.chunker.constants import NUMBERED_NOTE_HEADER_PATTERN


def create_chunker(
    path: str | Path, chapters: Sequence[Document]
) -> CommonChunker:
    book_path = Path(path)
    if book_path.name.endswith("DreamofTheRedChamber.pdf"):
        return CommonChunker(
            chapters, note_header=NUMBERED_NOTE_HEADER_PATTERN
        )
    if book_path.name.endswith("JourneytoTheWest.txt"):
        return CommonChunker(chapters)
    raise ValueError(f"不支持的文件路径：{book_path}")
