import re
import sys
from pathlib import Path

import pymupdf
from langchain_core.documents import Document

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from infrastructure.rag.book_info.book_catalog import BookSpec
from infrastructure.rag.extractor.common_extractor import CommonExtractor


_SINGLE_NEWLINE = re.compile(r"(?<!\n)\n(?!\n)")


def _normalize_layout_newlines(text: str) -> str:
    """删除普通文字之间的单个换行，保留结构性换行。"""
    def replace(match: re.Match[str]) -> str:
        before = text[match.start() - 1:match.start()]
        after = text[match.end():match.end() + 1]
        if not before or not after or before.isspace() or after.isspace():
            return "\n"
        return ""

    return _SINGLE_NEWLINE.sub(replace, text)


def _clean_page_text(page: pymupdf.Page) -> str:
    body_blocks = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        if block.get("type") != 0:
            continue

        text = "\n".join(
            "".join(span["text"] for span in line["spans"])
            for line in block["lines"]
        ).strip()
        if not text:
            continue

        x0, y0, x1, y1 = block["bbox"]
        footer = (
            y0 >= page.rect.height * 0.9
            and abs((x0 + x1) / 2 - page.rect.width / 2)
            <= page.rect.width * 0.15
            and y1 - y0 < page.rect.height * 0.05
            and len(text) <= 12
        )
        if not footer:
            body_blocks.append(text)

    return "\n\n".join(body_blocks)


class PDFExtractor(CommonExtractor):
    """按 PDF 书签提取章节。"""

    def __init__(self, book: BookSpec) -> None:
        self.book = book
        self.path = book.relative_path
        self.last_page = book.last_page
        self.chapter_heading = book.chapter_heading
        self.parse_chapter_number = book.parse_chapter_number

    def extract(self) -> list[Document]:
        """提取章节；last_page 是可选的最后正文页码。"""
        path = self.path
        last_page = self.last_page
        documents: list[Document] = []
        try:
            pdf = pymupdf.open(self.book.absolute_path)
        except pymupdf.FileNotFoundError as exc:
            raise FileNotFoundError(f"PDF 文件不存在：{path}") from exc
        with pdf:
            if last_page is not None and not 1 <= last_page <= len(pdf):
                raise ValueError(f"last_page 必须在 1 到 {len(pdf)} 之间")

            toc = pdf.get_toc()
            for index, (level, title, start_page) in enumerate(toc):
                heading = (
                    self.chapter_heading.match(title.strip())
                    if self.chapter_heading else None
                )
                if heading is None or start_page < 1:
                    continue
                if last_page is not None and start_page > last_page:
                    break

                end_page = last_page or len(pdf)
                for next_level, _, next_page in toc[index + 1:]:
                    if next_level <= level and next_page > start_page:
                        end_page = min(end_page, next_page - 1)
                        break

                parts = [
                    text
                    for page_index in range(start_page - 1, end_page)
                    if (text := _clean_page_text(pdf[page_index]))
                ]
                if parts:
                    content = _normalize_layout_newlines("\n".join(parts))
                    documents.append(
                        Document(
                            page_content=content,
                            metadata={
                                "source": str(path),
                                "chapter_number": self.parse_chapter_number(heading["number"]),
                                "chapter_title": " ".join(
                                    heading["title"].split()
                                ) or title.strip(),
                                "start_page": start_page,
                                "end_page": end_page,
                            },
                        )
                    )

        if not documents:
            raise ValueError(f"PDF 没有可用的章节书签：{path}")
        return documents


if __name__ == "__main__":
    from infrastructure.rag.book_info.book_catalog import DREAM_OF_THE_RED_CHAMBER

    book = DREAM_OF_THE_RED_CHAMBER
    chapters = PDFExtractor(book).extract()

    for label, chapter in (
        ("第一回", chapters[0]),
        ("中间一回", chapters[len(chapters) // 2]),
        ("最后一回", chapters[-1]),
    ):
        content = chapter.page_content
        middle = max(0, (len(content) - 200) // 2)
        print(f"\n{label}：{chapter.metadata}")
        for position, sample in (
            ("前 200 字", content[:200]),
            ("中间 200 字", content[middle:middle + 200]),
            ("后 200 字", content[-200:]),
        ):
            print(f"\n{position}：{sample}")
