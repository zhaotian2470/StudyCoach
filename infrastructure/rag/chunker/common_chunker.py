import re
import sys
from collections.abc import Sequence
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from infrastructure.rag.chunker.constants import NUMBERED_NOTE_HEADER_PATTERN
from infrastructure.rag.chunker.types import ContentType


_DEFAULT_CHUNK_SIZE = 600
_DEFAULT_CHUNK_OVERLAP = 100
_DEFAULT_CHUNK_SEPARATORS = (
    "\n\n", "\n", "。", "！", "？", "；", "，", " ", "",
)


class CommonChunker:
    def __init__(
        self,
        chapters: Sequence[Document],
        *,
        chunk_size: int = _DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = _DEFAULT_CHUNK_OVERLAP,
        note_header: str | None = None,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size 必须大于 0")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap 必须在 0 到 chunk_size 之间")

        self.chapters = chapters
        self._note_header = re.compile(note_header) if note_header else None
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=list(_DEFAULT_CHUNK_SEPARATORS),
            keep_separator="end",
        )

    def _split_sections(self, text: str) -> list[tuple[ContentType, str]]:
        """识别注释段；正文和注释分别切片。"""
        if self._note_header is None:
            return [(ContentType.BODY, text)]

        sections: list[tuple[ContentType, str]] = []
        position = 0
        for header in self._note_header.finditer(text):
            if header.start() < position:
                continue
            if body := text[position:header.start()]:
                sections.append((ContentType.BODY, body))

            note_end = len(text)
            sections.append((ContentType.NOTE, text[header.start():note_end]))
            position = note_end

        if tail := text[position:]:
            sections.append((ContentType.BODY, tail))
        return sections

    def chunk(self) -> list[Document]:
        """按回切片；长度和重叠量以字符计。"""
        chunks: list[Document] = []
        for chapter in self.chapters:
            parts: list[tuple[ContentType, str]] = []
            for content_type, content in self._split_sections(chapter.page_content):
                parts.extend(
                    (content_type, text)
                    for text in self._splitter.split_text(content)
                )

            for index, (content_type, content) in enumerate(parts):
                chunks.append(
                    Document(
                        page_content=content,
                        metadata={
                            **chapter.metadata,
                            "content_type": content_type,
                            "chunk_index": index,
                            "chunk_count": len(parts),
                        },
                    )
                )
        return chunks


if __name__ == "__main__":
    from infrastructure.rag.extractor.factory import create_extractor

    books_path = Path(__file__).resolve().parents[3] / "resources/books"
    for book, book_path, note_header in (
        (
            "红楼梦 PDF",
            books_path / "DreamofTheRedChamber.pdf",
            NUMBERED_NOTE_HEADER_PATTERN,
        ),
        (
            "西游记 TXT",
            books_path / "JourneytoTheWest.txt",
            None,
        ),
    ):
        chapters = create_extractor(book_path).extract()
        chunks = CommonChunker(chapters, note_header=note_header).chunk()
        body_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["content_type"] == ContentType.BODY
        ]
        note_chunks = [
            chunk for chunk in chunks
            if chunk.metadata["content_type"] == ContentType.NOTE
        ]

        print(f"\n{book}：{len(chapters)} 个章节，{len(chunks)} 个分片")
        middle = max(0, (len(body_chunks) - 3) // 2)
        samples = [
            ("正文前 3 个分片", body_chunks[:3]),
            ("正文中间 3 个分片", body_chunks[middle:middle + 3]),
            ("正文最后 3 个分片", body_chunks[-3:]),
        ]
        if note_chunks:
            samples.append(("全部注释分片", note_chunks))
        for label, selected in samples:
            print(f"\n{label}：")
            for index, chunk in enumerate(selected, start=1):
                print(f"\n{index}. {chunk.page_content}")
