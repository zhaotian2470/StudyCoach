import re
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")
_NOTE_HEADER = re.compile(
    r"(?m)^[ \t]*注释[ \t]*\n(?=[ \t]*\d+[.．、][ \t]*)"
)
_NOTE_ITEM = re.compile(r"^[ \t]*\d+[.．、][ \t]*")


class ContentType(StrEnum):
    BODY = "body"
    NOTE = "note"


def _normalize_layout_newlines(text: str) -> str:
    """仅删除普通文字之间的单个换行，保留结构性换行"""
    def replace(match: re.Match[str]) -> str:
        before = text[match.start() - 1:match.start()]
        after = text[match.end():match.end() + 1]
        if not before or not after:
            return "\n"
        if any(
            char.isspace()
            for char in (before, after)
        ):
            return "\n"
        return ""

    return _SINGLE_NEWLINE.sub(replace, text)


def _split_sections(text: str) -> list[tuple[ContentType, str]]:
    """识别注释段；正文和注释分别切片。"""
    sections: list[tuple[ContentType, str]] = []
    position = 0
    for header in _NOTE_HEADER.finditer(text):
        if header.start() < position:
            continue
        if body := text[position:header.start()]:
            sections.append((ContentType.BODY, body))

        note_end = len(text)
        for separator in re.finditer(r"\n{2,}", text[header.end():]):
            boundary = header.end() + separator.start()
            next_line = text[header.end() + separator.end():].split("\n", 1)[0]
            if next_line.strip() and not _NOTE_ITEM.match(next_line):
                note_end = boundary
                break

        sections.append((ContentType.NOTE, text[header.start():note_end]))
        position = note_end

    if tail := text[position:]:
        sections.append((ContentType.BODY, tail))
    return sections


def chunk_chapter_documents(
    chapters: Sequence[Document],
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    remove_single_newlines: bool = True,
) -> list[Document]:
    """按回切片；长度和重叠量以字符计。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap 必须在 0 到 chunk_size 之间")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""],
        keep_separator="end",
    )

    chunks: list[Document] = []
    for chapter in chapters:
        parts: list[tuple[ContentType, str]] = []
        for content_type, content in _split_sections(chapter.page_content):
            if remove_single_newlines:
                content = _normalize_layout_newlines(content)
            parts.extend(
                (content_type, text) for text in splitter.split_text(content)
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
    from pdf_extractor import extract_chapter_documents

    pdf_path = (
        Path(__file__).resolve().parents[2]
        / "resources/books/DreamofTheRedChamber.pdf"
    )
    chapters = extract_chapter_documents(pdf_path, last_page=1313)
    chunks = chunk_chapter_documents(chapters)

    body_chunks = [
        chunk for chunk in chunks
        if chunk.metadata["content_type"] == ContentType.BODY
    ]
    note_chunks = [
        chunk for chunk in chunks
        if chunk.metadata["content_type"] == ContentType.NOTE
    ]

    middle = (len(body_chunks) - 3) // 2
    for label, samples in (
        ("正文前 3 个分片", body_chunks[:3]),
        ("正文中间 3 个分片", body_chunks[middle:middle + 3]),
        ("正文最后 3 个分片", body_chunks[-3:]),
        ("全部注释分片", note_chunks),
    ):
        print(f"\n{label}：")
        for index, chunk in enumerate(samples, start=1):
            print(f"\n{index}. {chunk.page_content}")
