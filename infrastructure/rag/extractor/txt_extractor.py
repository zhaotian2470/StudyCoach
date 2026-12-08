"""按章节提取 TXT 内容。"""

import sys
from pathlib import Path

from langchain_core.documents import Document

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from infrastructure.rag.book_info.book_catalog import BookSpec
from infrastructure.rag.extractor.common_extractor import CommonExtractor


class TXTExtractor(CommonExtractor):
    """将带有“《》目录”标题的 TXT 提取为章节文档。"""

    def __init__(self, book: BookSpec) -> None:
        self.book = book
        self.path = book.relative_path
        self.chapter_heading = book.chapter_heading
        self.parse_chapter_number = book.parse_chapter_number

    def extract(self) -> list[Document]:
        try:
            text = self.book.absolute_path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"TXT 文件不存在：{self.path}") from exc
        headings = (
            list(self.chapter_heading.finditer(text))
            if self.chapter_heading else []
        )
        if not headings:
            raise ValueError(f"TXT 没有可用的章节标题：{self.path}")

        documents: list[Document] = []
        for index, heading in enumerate(headings):
            end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
            title = " ".join(heading["title"].split())
            body = text[heading.end():end].strip()
            number = heading["number"]
            documents.append(
                Document(
                    page_content=f"{heading['label']} {title}\n{body}",
                    metadata={
                        "source": str(self.path),
                        "chapter_number": self.parse_chapter_number(number) if number else 0,
                        "chapter_title": title,
                    },
                )
            )
        return documents


if __name__ == "__main__":
    from infrastructure.rag.book_info.book_catalog import JOURNEY_TO_THE_WEST

    chapters = TXTExtractor(JOURNEY_TO_THE_WEST).extract()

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
