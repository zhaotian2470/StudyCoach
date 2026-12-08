"""按章节提取 TXT 内容。"""

import re
import sys
from pathlib import Path

from langchain_core.documents import Document

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from infrastructure.rag.extractor.chapter_number import parse_chapter_number
from infrastructure.rag.extractor.common_extractor import CommonExtractor


_HEADING = re.compile(
    r"^《》目录[ \t\u3000]*"
    r"(?P<label>第(?P<number>[零〇一二三四五六七八九十百千两\d]+)回|附录)"
    r"[ \t\u3000]*(?P<title>[^\r\n]*)\r?$",
    re.MULTILINE,
)


class TXTExtractor(CommonExtractor):
    """将带有“《》目录”标题的 TXT 提取为章节文档。"""

    def __init__(self, txt_path: str | Path) -> None:
        self.path = Path(txt_path)

    def extract(self) -> list[Document]:
        if not self.path.is_file():
            raise FileNotFoundError(f"TXT 文件不存在：{self.path}")

        text = self.path.read_text(encoding="utf-8-sig")
        headings = list(_HEADING.finditer(text))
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
                        "source": str(self.path.resolve()),
                        "chapter_number": parse_chapter_number(number) if number else 0,
                        "chapter_title": title,
                    },
                )
            )
        return documents


if __name__ == "__main__":
    txt_path = (
        Path(__file__).resolve().parents[3]
        / "resources/books/JourneytoTheWest.txt"
    )
    chapters = TXTExtractor(txt_path).extract()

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
